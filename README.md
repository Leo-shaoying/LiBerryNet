# LiBerryNet (MMDetection 3.x)

Official implementation of **LiBerryNet: A Lightweight Wild Berry Detector with a Heterogeneous Backbone and Dynamic Feature Interaction**.

This repository is aligned with the revised manuscript. It provides the model implementation, the WildBerry training/validation configuration, dataset-specific configurations for Field-Blueberry and RaspberrySet, a COCO data validator, a model verification script, and a latency benchmark utility.

<p align="center">
  <img src="images/overall.png" alt="Overall architecture of LiBerryNet" width="90%">
</p>

## 1. Architecture

LiBerryNet consists of three components:

1. **Hybrid SHGNet backbone** (`liberrynet/backbones/my_backbone.py`): stage-wise heterogeneous local-detail and multi-scale-context branches, with MRF Blocks and Adaptive Gating Units (AG-Units) for feature extraction and cross-branch interaction.
2. **Light Neck** (`liberrynet/necks/my_neck.py`): a lightweight bidirectional feature pyramid combining DySample dynamic upsampling with DCRM-based feature recalibration and gated fusion.
3. **Efficient Decoder** (`liberrynet/dense_heads/my_head.py`): a grouped-convolution detection head using sigmoid binary cross-entropy (BCE) for classification and Focaler-DIoU for bounding-box regression.

### Architecture scaling used for the reported lightweight model

| Setting | Value |
| :--- | ---: |
| Backbone width multiplier | 0.25 |
| Backbone depth multiplier | 0.50 |
| Backbone output channels (P3/P4/P5) | 16 / 32 / 256 |
| Neck output channels | 72 per level |
| Detection head input channels | 72 / 72 / 72 |
| MRF activation | PReLU |
| Regression distribution bins (`reg_max`) | 16 (17 discrete bins per side in the implementation) |

The verification script reports **686,365 parameters (0.686 M)**, approximately **0.670 GFLOPs at 416 × 416**, and **1.586 GFLOPs at 640 × 640**. The 640 × 640 values round to 0.69 M and 1.6 G in the manuscript. FLOPs are counted as two operations per multiply-accumulate for convolution and linear layers; other operations are not included in this estimate.

## 2. Environment

The manuscript environment is Ubuntu 22.04, Python 3.10.15, PyTorch 2.3.1, and CUDA 12.1. The implementation targets MMDetection 3.x.

Install PyTorch/torchvision for the CUDA version available on your system first. Then install the OpenMMLab dependencies using the official compatibility instructions:

```bash
pip install -U openmim
mim install mmengine==0.10.5
mim install mmcv==2.1.0
pip install mmdet==3.3.0
pip install pycocotools
```

The pinned environment requirements are listed in `requirements.txt`. Add this repository to `PYTHONPATH` before running MMDetection tools:

```bash
LIBERRYNET_ROOT=/path/to/LiBerryNet-repository
export PYTHONPATH="${LIBERRYNET_ROOT}:${PYTHONPATH}"
```

The training and testing entry points (`tools/train.py` and `tools/test.py`) are provided by the MMDetection installation, not duplicated in this repository.

## 3. WildBerry data protocol

The WildBerry version used in the manuscript contains **3,164 training images and 176 validation images**. The predefined training subset is used for optimization; the predefined validation subset is used for checkpoint selection and reported WildBerry performance. **The WildBerry package used in this study does not provide an independent test subset.** Therefore, this repository intentionally does not alias the validation loader as a test loader and does not define a WildBerry `test_dataloader` or `test_evaluator`.

<p align="center">
  <img src="images/dataset.png" alt="WildBerry dataset examples" width="60%">
</p>

The default data root is `data/WildBerry/`. The expected COCO layout is:

```text
data/WildBerry/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
└── images/
    ├── train/
    └── val/
```

Set `LIBERRYNET_WILDBERRY_ROOT` to use a different data root, or edit `data_root` in `liberrynet/configs/liberrynet-wildberry.py`. The `file_name` field in each COCO JSON file should be relative to its split image directory (for example, `berry_001.jpg`, not `images/train/berry_001.jpg`). The image paths must resolve under the corresponding `images/<split>/` directory.

Validate the existing WildBerry data files without changing the partition:

```bash
python tools/validate_coco_dataset.py \
  --root data/WildBerry \
  --splits train val \
  --classes bilberries cloudberries crowberries lingonberries
```

The validator checks annotation files, image paths, category IDs and names, duplicate image IDs, and train/validation/test image-ID overlap. It does not create or modify splits.

## 4. Training and implementation settings

The WildBerry configuration is `liberrynet/configs/liberrynet-wildberry.py` and is aligned with Table 1 of the revised manuscript.

| Hyperparameter | Value | Hyperparameter | Value |
| :--- | :--- | :--- | :--- |
| Input image size | 640 × 640 | Warm-up epochs | 3 |
| Epochs | 300 | NMS IoU threshold | 0.7 |
| Batch size | 32 | Confidence threshold | 0.001 |
| Optimizer | SGD | Learning-rate schedule | Linear decay |
| Initial learning rate | 0.01 | Final learning rate | 0.0001 |
| Momentum | 0.937 | Box loss | Focaler-DIoU |
| Weight decay | 0.0005 | Classification loss | BCE |

Additional implementation details:

- Initialization: trained from scratch; `load_from=None`.
- Evaluation interval: every 5 epochs.
- Checkpoint selection: highest validation COCO `bbox_mAP` (mAP50:95).
- Image resizing: 640 × 640 with aspect ratio preserved.
- Data augmentation: random horizontal flip (probability 0.5) and photometric distortion during training; no random augmentation during validation.
- Data preprocessing: BGR input without channel reordering, mean `[103.53, 116.28, 123.675]`, standard deviation `[57.375, 57.12, 58.395]`, and padding divisor 32.
- Classification: sigmoid BCE with one-hot positive targets and all-zero background targets.
- Bounding-box regression: Focaler-DIoU. The head uses a distributional distance representation for box decoding; no separate Distribution Focal Loss term is configured.
- Four independent training seeds: `0`, `47`, `3047`, and `14514`.

### Run the four WildBerry training experiments

Run these commands from the MMDetection repository root after setting `PYTHONPATH` and preparing the data:

```bash
CONFIG="${LIBERRYNET_ROOT}/liberrynet/configs/liberrynet-wildberry.py"
for SEED in 0 47 3047 14514; do
  python tools/train.py "$CONFIG" \
    --work-dir "work_dirs/liberrynet_wildberry_seed${SEED}" \
    --cfg-options randomness.seed=${SEED}
done
```

The best checkpoint is selected using the validation mAP50:95. The four-run mean and standard deviation should be calculated from the four corresponding validation results. These are validation-set results, not independent test-set results.

## 5. Auxiliary datasets: Protocol A1

The manuscript's Field-Blueberry and RaspberrySet experiments use **Protocol A1**: each target dataset has its own LiBerryNet model, initialized from scratch and trained independently using that dataset's category definitions. The WildBerry checkpoint is not transferred to these experiments.

Configurations:

- `liberrynet/configs/liberrynet-field-blueberry.py`: one class, `blueberry`.
- `liberrynet/configs/liberrynet-raspberryset.py`: three classes, in this order: `Unripe Berries`, `Ripe Berries`, `Damaged Buds`.

Each auxiliary dataset configuration expects its existing train, validation, and held-out test partitions in this layout:

```text
data/<DatasetName>/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json
└── images/
    ├── train/
    ├── val/
    └── test/
```

Set `LIBERRYNET_FIELD_BLUEBERRY_ROOT` and `LIBERRYNET_RASPBERRYSET_ROOT` if the data are stored elsewhere. COCO category names must match the class names listed above. Use the validator before training:

```bash
python "${LIBERRYNET_ROOT}/tools/validate_coco_dataset.py" \
  --root data/Field-Blueberry \
  --splits train val test \
  --classes blueberry

python "${LIBERRYNET_ROOT}/tools/validate_coco_dataset.py" \
  --root data/RaspberrySet \
  --splits train val test \
  --classes "Unripe Berries" "Ripe Berries" "Damaged Buds"
```

Train each dataset independently with the same four seeds. For example:

```bash
FIELD_CONFIG="${LIBERRYNET_ROOT}/liberrynet/configs/liberrynet-field-blueberry.py"
for SEED in 0 47 3047 14514; do
  python tools/train.py "$FIELD_CONFIG" \
    --work-dir "work_dirs/field_blueberry_seed${SEED}" \
    --cfg-options randomness.seed=${SEED}
done

RASPBERRY_CONFIG="${LIBERRYNET_ROOT}/liberrynet/configs/liberrynet-raspberryset.py"
for SEED in 0 47 3047 14514; do
  python tools/train.py "$RASPBERRY_CONFIG" \
    --work-dir "work_dirs/raspberryset_seed${SEED}" \
    --cfg-options randomness.seed=${SEED}
done
```

After training, evaluate the best validation checkpoint for every seed on the held-out test subset:

```bash
for SEED in 0 47 3047 14514; do
  FIELD_CKPT=$(find "work_dirs/field_blueberry_seed${SEED}" -name 'best_coco_bbox_mAP*.pth' -print -quit)
  python tools/test.py "$FIELD_CONFIG" "$FIELD_CKPT" \
    --work-dir "work_dirs/field_blueberry_test_seed${SEED}"
done

for SEED in 0 47 3047 14514; do
  RASPBERRY_CKPT=$(find "work_dirs/raspberryset_seed${SEED}" -name 'best_coco_bbox_mAP*.pth' -print -quit)
  python tools/test.py "$RASPBERRY_CONFIG" "$RASPBERRY_CKPT" \
    --work-dir "work_dirs/raspberryset_test_seed${SEED}"
done
```

The test dataloader and COCO bbox evaluator are explicitly configured for both auxiliary datasets. The exact split files and image counts used in the experiments must be retained; this repository does not invent or regenerate their train/validation/test partitions.

## 6. Latency and FPS benchmarking

`tools/benchmark_latency.py` uses batch size 1, 50 warm-up iterations, and 200 timed iterations. For each requested input size, it reports convolution/linear FLOPs (2 operations per multiply-accumulate), mean latency, sample standard deviation, and FPS (`1000 / mean latency in ms`). CUDA synchronization is performed around timed GPU iterations. The timer begins with a pre-allocated input tensor and excludes disk I/O, image decoding, resizing, and normalization. Use `--include-postprocess` to include bounding-box decoding and multiclass NMS, matching the timing scope described in the response letter. The FLOPs estimate excludes pooling, activation, indexing, and NMS operations.

### GPU multi-resolution benchmark (Figure 10)

Use the seed-0 WildBerry checkpoint and NVIDIA GeForce RTX 4090:

```bash
python "${LIBERRYNET_ROOT}/tools/benchmark_latency.py" \
  --config "${LIBERRYNET_ROOT}/liberrynet/configs/liberrynet-wildberry.py" \
  --checkpoint /path/to/seed0_best_checkpoint.pth \
  --device cuda \
  --img-size 320 416 640 768 1280 \
  --warmup 50 --iters 200 --include-postprocess
```

Figure 10 in the manuscript uses the model trained with random seed 0.

### Restricted-thread CPU benchmark (Table 10)

Use AMD EPYC 7H12, set the intra-operation thread count to 1 or 2, and keep inter-operation threads at 1:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "${LIBERRYNET_ROOT}/tools/benchmark_latency.py" \
  --config "${LIBERRYNET_ROOT}/liberrynet/configs/liberrynet-wildberry.py" \
  --checkpoint /path/to/seed0_best_checkpoint.pth \
  --device cpu --threads 1 --interop-threads 1 \
  --img-size 416 640 --warmup 50 --iters 200 --include-postprocess

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python "${LIBERRYNET_ROOT}/tools/benchmark_latency.py" \
  --config "${LIBERRYNET_ROOT}/liberrynet/configs/liberrynet-wildberry.py" \
  --checkpoint /path/to/seed0_best_checkpoint.pth \
  --device cpu --threads 2 --interop-threads 1 \
  --img-size 416 640 --warmup 50 --iters 200 --include-postprocess
```

The exact hardware, software, checkpoint, and timing command used for the reported measurements should be retained with the experiment logs. If Table 10 reports one FLOPs value for both input sizes, label it explicitly as the 640 × 640 reference FLOPs; otherwise, use the size-specific FLOPs printed by this utility.

## 7. Verification

Run the repository-level verification script from the LiBerryNet repository root:

```bash
cd "$LIBERRYNET_ROOT"
python tools/verify_model.py
```

It checks configuration syntax and key settings, the model parameter count, approximate FLOPs at 416 × 416 and 640 × 640, multi-scale forward shapes, BCE/Focaler-DIoU loss computation, backward gradients for a two-image batch, and inference decoding/NMS. If MMDetection is not installed, a lightweight mock registry is used for unit-level checks; this is not a substitute for full MMDetection training or evaluation.

## 8. Reported comparison results

The revised manuscript reports the following WildBerry comparison results (mAP50:95, mean ± SD over four runs):

| Category | Model | mAP50:95 (%) | Params (M) | FLOPs (G) | Size (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| General-purpose | YOLOv9-tiny | 57.76 ± 0.42 | 1.73 | 6.44 | 4.01 |
| General-purpose | YOLOv10n | 57.52 ± 0.30 | 2.27 | 6.53 | 5.51 |
| General-purpose | Faster R-CNN | 55.00 ± 0.08 | 41.36 | 182.0 | 83.4 |
| General-purpose | DETR | 53.41 ± 0.07 | 6.09 | 11.7 | 11.8 |
| Lightweight/mobile | LeYOLO | 53.04 ± 0.05 | 1.08 | 2.5 | 2.7 |
| Lightweight/mobile | MobileDet | 45.05 ± 0.27 | 3.48 | 3.65 | 6.89 |
| Fruit/berry-specific | WildB-YOLO | 52.30 ± 0.08 | 0.62 | 2.5 | 1.5 |
| Fruit/berry-specific | ForestBerryNet | 51.02 ± 0.08 | 0.38 | 1.4 | 1.2 |
| Fruit/berry-specific | Light-CSPNet | 53.20 ± 0.15 | 5.96 | 27 | 12.1 |
| Fruit/berry-specific | Detect-COF | 51.77 ± 0.05 | 1.81 | 6.9 | 3.9 |
| Fruit/berry-specific | RTFD | 48.19 ± 0.08 | 1.26 | 1.44 | 2.5 |
| Fruit/berry-specific | YOLOv10n-CGD | 51.05 ± 0.07 | 1.72 | 4.8 | 4.5 |
| Fruit/berry-specific | YOLO-LM | 54.25 ± 0.06 | 10.17 | 19.5 | 19.8 |
| Fruit/berry-specific | Pineapple-YOLO | 53.48 ± 0.10 | 6.01 | 13.2 | 11.7 |
| Fruit/berry-specific | TP-YOLO | 46.45 ± 0.05 | 0.81 | 8.5 | 1.9 |
| Proposed | **LiBerryNet** | **52.92 ± 0.13** | **0.69** | **1.6** | **1.8** |

Note: the 1.8 MB model-size value is transcribed from the manuscript and is not independently verified by the model verification script. Reproducing the serialized checkpoint size requires specifying the checkpoint format, precision, and whether optimizer state is included.

### Qualitative results on auxiliary datasets (Protocol A1)

The additional Field-Blueberry and RaspberrySet experiments are dataset-specific independent-training evaluations (Protocol A1), not zero-shot transfer of a WildBerry-trained detector.

<p align="center">
  <img src="images/Generalisation.png" alt="Qualitative detection results on Field-Blueberry and RaspberrySet" width="90%">
</p>

### Visualisation in challenging scenarios

Qualitative heatmap visualisations comparing the baseline model and LiBerryNet under challenging scenarios (occlusion, small objects, overexposure, and low illumination).

<p align="center">
  <img src="images/Challenge.png" alt="Heatmap visualisations in challenging scenarios" width="90%">
</p>
