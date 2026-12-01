"""Measure LiBerryNet latency/FPS on GPU or CPU with a fixed timing protocol.

Timing starts from a pre-allocated network input tensor and excludes
file I/O, image decoding, resizing, and normalization. With --include-postprocess,
model forward propagation, box decoding, and multiclass NMS are included.
"""

import argparse
import os
import statistics
import sys
import time
import warnings

import torch
from mmengine.config import Config, DictAction
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import liberrynet  # noqa: F401, E402


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark_one(model, device, image_size, warmup, iterations, include_postprocess):
    # Pre-allocated tensor: preprocessing and I/O are intentionally excluded.
    image = torch.randn(1, 3, image_size, image_size, device=device)
    img_metas = [
        dict(
            img_shape=(image_size, image_size),
            ori_shape=(image_size, image_size),
            scale_factor=(1.0, 1.0),
        )
    ]

    def run_once():
        features = model.extract_feat(image)
        cls_scores, reg_preds = model.bbox_head(features)
        if include_postprocess:
            model.bbox_head.predict_by_feat(
                cls_scores,
                reg_preds,
                img_metas,
                rescale=False,
                with_nms=True,
            )

    for _ in range(warmup):
        run_once()
    _sync(device)

    durations_ms = []
    for _ in range(iterations):
        _sync(device)
        start = time.perf_counter()
        run_once()
        _sync(device)
        durations_ms.append((time.perf_counter() - start) * 1000.0)

    mean_ms = statistics.mean(durations_ms)
    sd_ms = statistics.stdev(durations_ms) if len(durations_ms) > 1 else 0.0
    fps = 1000.0 / mean_ms
    return mean_ms, sd_ms, fps


def estimate_flops(model, device, image_size):
    """Estimate convolution/linear FLOPs using 2 operations per MAC.

    This follows the counting convention used by tools/verify_model.py.
    Non-convolutional operations (e.g., pooling, activation, indexing, and NMS)
    are not included.
    """
    total_flops = [0]
    hooks = []

    def conv_hook(module, inputs, output):
        macs = (
            (module.in_channels // module.groups)
            * module.out_channels
            * module.kernel_size[0]
            * module.kernel_size[1]
            * output.shape[2]
            * output.shape[3]
        )
        total_flops[0] += 2 * macs

    def linear_hook(module, inputs, output):
        macs = module.in_features * module.out_features * (inputs[0].numel() // module.in_features)
        total_flops[0] += 2 * macs

    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    image = torch.zeros(1, 3, image_size, image_size, device=device)
    with torch.inference_mode():
        features = model.extract_feat(image)
        model.bbox_head(features)

    for hook in hooks:
        hook.remove()
    return total_flops[0] / 1e9


def main():
    parser = argparse.ArgumentParser(description='LiBerryNet latency/FPS benchmark')
    parser.add_argument('--config', required=True, help='MMDetection config path')
    parser.add_argument('--checkpoint', required=True, help='Trained checkpoint path')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=1, help='CPU intra-op thread count')
    parser.add_argument('--interop-threads', type=int, default=1, help='CPU inter-op thread count')
    parser.add_argument('--img-size', type=int, nargs='+', default=[416, 640])
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iters', type=int, default=200)
    parser.add_argument('--include-postprocess', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()

    if args.warmup < 0 or args.iters < 2:
        parser.error('--warmup must be >= 0 and --iters must be >= 2')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is not available.')
    if args.device == 'cpu':
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.interop_threads)

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg['custom_imports'])

    model = MODELS.build(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f'Checkpoint mismatch: missing={incompatible.missing_keys}, '
            f'unexpected={incompatible.unexpected_keys}'
        )

    device = torch.device(args.device)
    model = model.to(device).eval()
    params = sum(parameter.numel() for parameter in model.parameters())
    scope = 'forward + decode + NMS' if args.include_postprocess else 'backbone + neck + head forward'
    print(f'Device: {args.device}; CPU intra/inter-op threads: {args.threads}/{args.interop_threads}')
    print(f'Parameters: {params:,} ({params / 1e6:.6f} M)')
    print(f'Timing scope: {scope}; preprocessing and I/O excluded')
    print(f'Warm-up: {args.warmup}; timed iterations: {args.iters}; batch size: 1')
    print('Input | FLOPs (G) | Latency mean ± SD (ms) | FPS')
    print('-' * 68)

    for image_size in args.img_size:
        flops_g = estimate_flops(model, device, image_size)
        mean_ms, sd_ms, fps = benchmark_one(
            model,
            device,
            image_size,
            args.warmup,
            args.iters,
            args.include_postprocess,
        )
        print(f'{image_size:4d}x{image_size:<4d} | {flops_g:8.4f} | {mean_ms:8.2f} ± {sd_ms:6.2f} | {fps:7.2f}')

    if not args.include_postprocess:
        warnings.warn(
            'This run excludes box decoding and NMS. Use --include-postprocess to match '
            'the manuscript timing scope if that is how the reported measurements were obtained.',
            UserWarning,
        )


if __name__ == '__main__':
    main()
