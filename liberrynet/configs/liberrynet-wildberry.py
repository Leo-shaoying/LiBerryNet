"""LiBerryNet configuration for the WildBerry train/validation protocol.

The WildBerry release used in the manuscript provides 3,164 training images and
176 validation images. No independent WildBerry test split is configured here.
"""

import os

# MMDetection 3.x custom module registration.
default_scope = 'mmdet'
custom_imports = dict(imports=['liberrynet'], allow_failed_imports=False)

# Override with --cfg-options randomness.seed=47, 3047, or 14514 for repeated runs.
randomness = dict(seed=0, deterministic=False)

# Dataset paths can be overridden with LIBERRYNET_WILDBERRY_ROOT.
dataset_type = 'CocoDataset'
data_root = os.environ.get('LIBERRYNET_WILDBERRY_ROOT', 'data/WildBerry/')
if not data_root.endswith(os.sep):
    data_root += os.sep
class_names = ('bilberries', 'cloudberries', 'crowberries', 'lingonberries')
num_classes = len(class_names)
metainfo = dict(classes=class_names)

# Architecture settings used for the reported lightweight model complexity.
# width=0.25, depth=0.50, neck width=72 -> 0.686365M parameters / 1.585567 GFLOPs
model = dict(
    type='SingleStageDetector',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[103.53, 116.28, 123.675],
        std=[57.375, 57.12, 58.395],
        bgr_to_rgb=False,
        pad_size_divisor=32,
    ),
    backbone=dict(
        type='Hybrid_SHGNet',
        in_channels=3,
        width_multiple=0.25,
        depth_multiple=0.50,
        max_channels=1024,
        mrf_act='prelu',
        init_cfg=None,
    ),
    neck=dict(
        type='LightNeck',
        in_channels=[16, 32, 256],
        out_channels=72,
        depth_multiple=0.50,
        mrf_act='prelu',
    ),
    bbox_head=dict(
        type='EfficientDecoder',
        num_classes=num_classes,
        in_channels=[72, 72, 72],
        reg_max=16,
        strides=[8, 16, 32],
        loss_cls=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            loss_weight=1.0,
        ),
        loss_bbox=dict(
            type='FocalerDIoULoss',
            d=0.0,
            u=0.95,
            loss_weight=2.0,
        ),
    ),
    train_cfg=dict(
        assigner=dict(
            type='SimOTAAssigner',
            center_radius=2.5,
            iou_calculator=dict(type='BboxOverlaps2D'),
        ),
        sampler=dict(type='PseudoSampler'),
        allowed_border=-1,
        pos_weight=-1,
        debug=False,
    ),
    test_cfg=dict(
        nms_pre=2000,
        score_thr=0.001,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
    ),
)

# Training augmentation and deterministic validation preprocessing.
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackDetInputs'),
]

eval_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'),
    ),
]

train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=1),
        pipeline=train_pipeline,
        backend_args=None,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='images/val/'),
        test_mode=True,
        pipeline=eval_pipeline,
        backend_args=None,
    ),
)

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric='bbox',
    classwise=True,
    format_only=False,
    backend_args=None,
)

# WildBerry has no independent test split in the version used for the manuscript.
# Therefore, no test_dataloader or test_evaluator is defined for this config.

# 300 epochs; 3-epoch linear warm-up; linear decay to 1% of initial LR (0.0001).
max_epochs = 300
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=5)
val_cfg = dict(type='ValLoop')

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.01, momentum=0.937, weight_decay=0.0005),
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=True,
        begin=0,
        end=3,
        convert_to_iter_based=True,
    ),
    dict(
        type='LinearLR',
        start_factor=1.0,
        end_factor=0.01,
        by_epoch=True,
        begin=3,
        end=max_epochs,
    ),
]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=5,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        rule='greater',
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
