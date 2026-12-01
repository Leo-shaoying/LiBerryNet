# Revision notes

This revision is based on the original `LiBerryNet-main` source tree and updates the implementation/configuration to the revised manuscript.

## Model and training alignment

- Added explicit backbone width/depth scaling (`0.25` / `0.50`) and a 72-channel Light Neck configuration. The resulting implementation has 686,365 trainable parameters and approximately 1.586 GFLOPs at 640 × 640 under the counting convention used by `tools/verify_model.py`.
- Updated the training configuration to SGD (LR 0.01, momentum 0.937, weight decay 0.0005), batch size 32, 300 epochs, 3-epoch linear warm-up, linear decay to 0.0001, BCE classification, and Focaler-DIoU regression.
- Removed the separate Quality Focal Loss / Distribution Focal Loss training terms from the original head implementation to match the revised manuscript's BCE + Focaler-DIoU objective.
- Corrected batch-wise positive-index offsets in the detection-head loss computation.
- Kept the inference confidence threshold at 0.001 and NMS IoU threshold at 0.7.

## Dataset and reproducibility support

- WildBerry uses its predefined train/validation subsets only; no independent WildBerry test loader is defined.
- Added complete Protocol A1 configurations for independently training and testing Field-Blueberry and RaspberrySet.
- Added COCO split validation, model verification, and standardized GPU/CPU latency benchmark utilities.
- Expanded the README with data layout, training commands, four-seed protocol, auxiliary dataset classes, and benchmarking commands.

## Important reproducibility note

The width/depth scaling and 72-channel neck setting were selected to reproduce the manuscript's reported model complexity (0.69 M parameters and 1.6 G FLOPs). The original source tree did not contain these scaling settings. Therefore, the revised implementation's mAP values must not be represented as independently reproduced until the exact manuscript data partitions are used and the four-seed training/evaluation runs are completed or matched against the original experiment logs/checkpoints.

## V2 review follow-up

- Extended the model verification script to report the convolution/linear FLOPs estimate at both 416 × 416 and 640 × 640.
- Extended the latency benchmark to report FLOPs for each requested input resolution using the same counting convention as the verification script.
- Clarified that FLOPs depend on input resolution and that the benchmark excludes image loading and preprocessing while optionally including box decoding and NMS.
- Expanded auxiliary-dataset README commands to run held-out test evaluation for all four random seeds.
