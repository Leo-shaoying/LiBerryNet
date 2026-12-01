"""Standalone/ MMDetection verification for the revised LiBerryNet implementation.

Checks:
1. Python syntax and key manuscript-aligned configuration values.
2. Model parameter count and 640x640 FLOPs.
3. Multi-scale feature shapes and forward propagation.
4. BCE + Focaler-DIoU loss computation and backward gradients for batch size 2.
5. Inference decoding and NMS output structure.
6. Auxiliary Field-Blueberry / RaspberrySet test-loader configuration completeness.

Without MMDetection installed, a small registry/assigner/sampler shim is used only for
unit-level checks. It does not replace a full MMDetection training/evaluation run.
"""

import ast
import glob
import os
import runpy
import sys
import types
import warnings

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _setup_mock_mmdet_if_needed():
    try:
        import mmdet  # noqa: F401
        import mmengine  # noqa: F401
        return False
    except ImportError:
        pass

    def make_pkg(name):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        return module

    make_pkg('mmengine')
    mm_model = make_pkg('mmengine.model')

    class BaseModule(nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()
            self.init_cfg = init_cfg

        def init_weights(self):
            pass

    mm_model.BaseModule = BaseModule

    mm_struct = make_pkg('mmengine.structures')

    class InstanceData:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def clone(self):
            return InstanceData(**self.__dict__)

    mm_struct.InstanceData = InstanceData

    make_pkg('mmdet')
    mmdet_reg = make_pkg('mmdet.registry')

    class DummyRegistry:
        def __init__(self):
            self._mods = {}

        def register_module(self):
            def decorator(cls):
                self._mods[cls.__name__] = cls
                return cls
            return decorator

        def build(self, cfg, default_args=None):
            cfg = dict(cfg)
            module_type = cfg.pop('type')
            if module_type not in self._mods:
                raise KeyError(f'Mock registry does not contain {module_type}')
            if default_args:
                for key, value in default_args.items():
                    cfg.setdefault(key, value)
            return self._mods[module_type](**cfg)

    MODELS = DummyRegistry()
    TASK_UTILS = DummyRegistry()
    mmdet_reg.MODELS = MODELS
    mmdet_reg.TASK_UTILS = TASK_UTILS

    class StrictBCELoss(nn.Module):
        def __init__(self, use_sigmoid=True, loss_weight=1.0):
            super().__init__()
            assert use_sigmoid is True
            self.loss_weight = float(loss_weight)

        def forward(self, pred, target, avg_factor=None):
            assert pred.shape == target.shape
            assert target.dtype.is_floating_point
            loss = F.binary_cross_entropy_with_logits(pred, target, reduction='sum')
            denom = float(avg_factor) if avg_factor is not None else max(1.0, float(target.numel()))
            return self.loss_weight * loss / denom

    class DummyAssigner:
        def __init__(self, **kwargs):
            pass

        def assign(self, pred_instances, gt_instances):
            count = pred_instances.priors.size(0)
            num_gt = gt_instances.bboxes.size(0)
            assigned = torch.zeros(count, dtype=torch.long, device=pred_instances.priors.device)
            if num_gt > 0 and count > 0:
                assigned[0] = 1
            if num_gt > 1 and count > 1:
                assigned[1] = 2
            return InstanceData(assigned_gt_inds=assigned)

    class DummySampler:
        def __init__(self, **kwargs):
            pass

        def sample(self, assign_result, pred_instances, gt_instances):
            pos_inds = torch.nonzero(assign_result.assigned_gt_inds > 0, as_tuple=False).squeeze(1)
            neg_inds = torch.nonzero(assign_result.assigned_gt_inds == 0, as_tuple=False).squeeze(1)
            gt_idx = assign_result.assigned_gt_inds[pos_inds] - 1
            gt_boxes = gt_instances.bboxes.tensor if hasattr(gt_instances.bboxes, 'tensor') else gt_instances.bboxes
            return InstanceData(
                pos_inds=pos_inds,
                neg_inds=neg_inds,
                pos_gt_bboxes=gt_boxes[gt_idx],
                pos_gt_labels=gt_instances.labels[gt_idx],
            )

    MODELS._mods['CrossEntropyLoss'] = StrictBCELoss
    TASK_UTILS._mods['SimOTAAssigner'] = DummyAssigner
    TASK_UTILS._mods['PseudoSampler'] = DummySampler

    make_pkg('mmdet.models')
    make_pkg('mmdet.models.dense_heads')
    bdh = make_pkg('mmdet.models.dense_heads.base_dense_head')
    bdh.BaseDenseHead = BaseModule

    model_utils = make_pkg('mmdet.models.utils')

    def multi_apply(func, *args):
        mapped = list(map(func, *args))
        return tuple(map(list, zip(*mapped)))

    model_utils.multi_apply = multi_apply

    make_pkg('mmdet.models.task_modules')
    prior_gen = make_pkg('mmdet.models.task_modules.prior_generators')

    class MlvlPointGenerator:
        def __init__(self, strides):
            self.strides = [(stride, stride) for stride in strides]
            self.num_base_priors = [1 for _ in strides]

        def grid_priors(self, featmap_sizes, device='cpu'):
            outputs = []
            for (height, width), (sx, sy) in zip(featmap_sizes, self.strides):
                ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * sy
                xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * sx
                yy, xx = torch.meshgrid(ys, xs, indexing='ij')
                outputs.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1))
            return outputs

    prior_gen.MlvlPointGenerator = MlvlPointGenerator

    make_pkg('mmdet.structures')
    bbox_pkg = make_pkg('mmdet.structures.bbox')

    class HorizontalBoxes:
        def __init__(self, tensor):
            self.tensor = tensor

        def __len__(self):
            return int(self.tensor.shape[0])

        def clip_(self, img_shape):
            height, width = img_shape
            self.tensor[:, 0::2].clamp_(0, width)
            self.tensor[:, 1::2].clamp_(0, height)

    bbox_pkg.HorizontalBoxes = HorizontalBoxes

    make_pkg('mmdet.models.losses')
    loss_utils = make_pkg('mmdet.models.losses.utils')

    def weight_reduce_loss(loss, weight=None, reduction='mean', avg_factor=None):
        if weight is not None:
            loss = loss * weight
        if reduction == 'sum':
            return loss.sum()
        if reduction == 'mean':
            return loss.sum() / float(avg_factor) if avg_factor is not None else loss.mean()
        return loss

    loss_utils.weight_reduce_loss = weight_reduce_loss
    return True


def _check_configurations():
    config_dir = os.path.join(REPO_ROOT, 'liberrynet', 'configs')
    config_files = sorted(glob.glob(os.path.join(config_dir, '*.py')))
    for path in config_files:
        with open(path, 'r', encoding='utf-8') as file_obj:
            ast.parse(file_obj.read(), filename=path)

    wild = runpy.run_path(os.path.join(config_dir, 'liberrynet-wildberry.py'))
    assert wild['train_dataloader']['batch_size'] == 32
    assert wild['max_epochs'] == 300
    assert wild['train_cfg']['val_interval'] == 5
    assert wild['optim_wrapper']['optimizer']['type'] == 'SGD'
    assert wild['optim_wrapper']['optimizer']['lr'] == 0.01
    assert wild['optim_wrapper']['optimizer']['momentum'] == 0.937
    assert wild['optim_wrapper']['optimizer']['weight_decay'] == 0.0005
    assert wild['param_scheduler'][0]['end'] == 3
    assert wild['param_scheduler'][1]['end_factor'] == 0.01
    assert wild['model']['backbone']['width_multiple'] == 0.25
    assert wild['model']['backbone']['depth_multiple'] == 0.50
    assert wild['model']['neck']['out_channels'] == 72
    assert wild['model']['bbox_head']['in_channels'] == [72, 72, 72]
    assert wild['model']['bbox_head']['loss_cls']['type'] == 'CrossEntropyLoss'
    assert wild['model']['bbox_head']['loss_cls']['use_sigmoid'] is True
    assert wild['model']['bbox_head']['loss_bbox']['type'] == 'FocalerDIoULoss'
    assert wild['model']['test_cfg']['score_thr'] == 0.001
    assert wild['model']['test_cfg']['nms']['iou_threshold'] == 0.7
    assert any(step['type'] == 'PhotoMetricDistortion' for step in wild['train_pipeline'])
    assert any(step['type'] == 'RandomFlip' for step in wild['train_pipeline'])
    assert 'test_dataloader' not in wild and 'test_evaluator' not in wild

    field = runpy.run_path(os.path.join(config_dir, 'liberrynet-field-blueberry.py'))
    raspberry = runpy.run_path(os.path.join(config_dir, 'liberrynet-raspberryset.py'))
    for name, cfg, classes in (
        ('Field-Blueberry', field, ('blueberry',)),
        ('RaspberrySet', raspberry, ('Unripe Berries', 'Ripe Berries', 'Damaged Buds')),
    ):
        assert tuple(cfg['class_names']) == classes, f'{name}: incorrect class metadata'
        assert cfg['test_dataloader']['batch_size'] == 1
        assert cfg['test_dataloader']['dataset']['test_mode'] is True
        assert cfg['test_dataloader']['dataset']['ann_file'] == 'annotations/instances_test.json'
        assert cfg['test_evaluator']['metric'] == 'bbox'
        assert cfg['test_evaluator']['ann_file'].endswith('annotations/instances_test.json')

    print(f'[OK] Parsed and checked {len(config_files)} configuration file(s).')
    print('[OK] WildBerry is train/validation only; auxiliary datasets define independent test loaders.')


def main():
    torch.set_num_threads(1)
    mocked = _setup_mock_mmdet_if_needed()
    print(f'Environment mode: {"PyTorch standalone (mocked MMDetection)" if mocked else "Full MMDetection"}')

    _check_configurations()

    from mmengine.structures import InstanceData
    from mmdet.structures.bbox import HorizontalBoxes
    from liberrynet.backbones import Hybrid_SHGNet
    from liberrynet.necks import LightNeck
    from liberrynet.dense_heads import EfficientDecoder

    backbone = Hybrid_SHGNet(width_multiple=0.25, depth_multiple=0.50, mrf_act='prelu')
    neck = LightNeck(
        in_channels=backbone.out_channels,
        out_channels=72,
        depth_multiple=0.50,
        mrf_act='prelu',
    )
    train_cfg = dict(
        assigner=dict(type='SimOTAAssigner', center_radius=2.5),
        sampler=dict(type='PseudoSampler'),
    )
    test_cfg = dict(
        nms_pre=2000,
        score_thr=0.001,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
    )
    head = EfficientDecoder(
        num_classes=4,
        in_channels=[72, 72, 72],
        reg_max=16,
        train_cfg=train_cfg,
        test_cfg=test_cfg,
    )
    head.init_weights()

    count_params = lambda module: sum(parameter.numel() for parameter in module.parameters())
    backbone_params = count_params(backbone)
    neck_params = count_params(neck)
    head_params = count_params(head)
    total_params = backbone_params + neck_params + head_params
    print(
        f'[OK] Params: Backbone={backbone_params:,} ({backbone_params / 1e6:.3f}M), '
        f'Neck={neck_params:,} ({neck_params / 1e6:.3f}M), '
        f'Head={head_params:,} ({head_params / 1e6:.3f}M) -> '
        f'TOTAL={total_params:,} ({total_params / 1e6:.3f}M)'
    )
    assert abs(total_params - 686365) <= 5, f'Unexpected parameter count: {total_params}'

    def estimate_flops(image_size, capture_shapes=False):
        flops = [0]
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
            flops[0] += 2 * macs

        def linear_hook(module, inputs, output):
            macs = module.in_features * module.out_features * (inputs[0].numel() // module.in_features)
            flops[0] += 2 * macs

        for module in (backbone, neck, head):
            for submodule in module.modules():
                if isinstance(submodule, nn.Conv2d):
                    hooks.append(submodule.register_forward_hook(conv_hook))
                elif isinstance(submodule, nn.Linear):
                    hooks.append(submodule.register_forward_hook(linear_hook))

        x = torch.randn(1, 3, image_size, image_size)
        with torch.no_grad():
            backbone_features = backbone(x)
            neck_features = neck(backbone_features)
            cls_outputs, reg_outputs = head(neck_features)
        for hook in hooks:
            hook.remove()
        if capture_shapes:
            return flops[0] / 1e9, backbone_features, neck_features, cls_outputs, reg_outputs
        return flops[0] / 1e9

    flops_416 = estimate_flops(416)
    flops_640, backbone_features, neck_features, cls_outputs, reg_outputs = estimate_flops(640, capture_shapes=True)
    print(f'[OK] Backbone feature shapes @640: {[tuple(t.shape) for t in backbone_features]}')
    print(f'[OK] Neck feature shapes @640:     {[tuple(t.shape) for t in neck_features]}')
    print(f'[OK] Estimated FLOPs @416x416: {flops_416:.6f} GFLOPs')
    print(f'[OK] Estimated FLOPs @640x640: {flops_640:.6f} GFLOPs')
    assert 0.64 <= flops_416 <= 0.70, f'Unexpected 416 FLOPs: {flops_416:.6f}G'
    assert 1.55 <= flops_640 <= 1.62, f'Unexpected 640 FLOPs: {flops_640:.6f}G'

    # Multi-image loss/backward test also checks per-image positive-index offsets.
    x_batch = torch.randn(2, 3, 640, 640)
    cls_batch, reg_batch = head(neck(backbone(x_batch)))
    gt_instances = [
        InstanceData(
            bboxes=HorizontalBoxes(torch.tensor([[10.0, 10.0, 50.0, 50.0], [100.0, 120.0, 160.0, 180.0]])),
            labels=torch.tensor([0, 2], dtype=torch.long),
        ),
        InstanceData(
            bboxes=HorizontalBoxes(torch.tensor([[20.0, 30.0, 70.0, 90.0]])),
            labels=torch.tensor([1], dtype=torch.long),
        ),
    ]
    img_metas = [
        dict(img_shape=(640, 640), ori_shape=(640, 640), scale_factor=(1.0, 1.0)),
        dict(img_shape=(640, 640), ori_shape=(640, 640), scale_factor=(1.0, 1.0)),
    ]
    losses = head.loss_by_feat(cls_batch, reg_batch, gt_instances, img_metas)
    assert set(losses) == {'loss_cls', 'loss_bbox'}, f'Unexpected loss keys: {set(losses)}'
    total_loss = losses['loss_cls'] + losses['loss_bbox']
    total_loss.backward()

    for name, module in [('Backbone', backbone), ('Neck', neck), ('Head', head)]:
        has_grad = any(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all()
            and parameter.grad.abs().sum() > 0
            for parameter in module.parameters()
        )
        assert has_grad, f'{name} received no finite non-zero gradients'
    print(
        f'[OK] BCE + Focaler-DIoU loss/backward (B=2): '
        f'loss_cls={losses["loss_cls"].item():.4f}, loss_bbox={losses["loss_bbox"].item():.4f}'
    )

    with torch.no_grad():
        predictions = head.predict_by_feat(
            cls_outputs,
            reg_outputs,
            [img_metas[0]],
            rescale=True,
            with_nms=True,
        )
    assert isinstance(predictions[0].bboxes, torch.Tensor)
    assert predictions[0].bboxes.ndim == 2 and predictions[0].bboxes.shape[-1] == 4
    print(
        f'[OK] Decode + NMS: boxes={tuple(predictions[0].bboxes.shape)}, '
        f'scores={tuple(predictions[0].scores.shape)}'
    )
    print('ALL CHECKS PASSED.')


if __name__ == '__main__':
    main()
