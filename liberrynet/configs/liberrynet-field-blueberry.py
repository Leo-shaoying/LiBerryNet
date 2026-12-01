"""Protocol A1: independently train LiBerryNet on Field-Blueberry, then test."""

import os

_base_ = ['./liberrynet-wildberry.py']

data_root = os.environ.get('LIBERRYNET_FIELD_BLUEBERRY_ROOT', 'data/Field-Blueberry/')
if not data_root.endswith(os.sep):
    data_root += os.sep
class_names = ('blueberry',)
num_classes = len(class_names)
metainfo = dict(classes=class_names)
dataset_type = 'CocoDataset'

model = dict(bbox_head=dict(num_classes=num_classes))

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/train/'),
    )
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='images/val/'),
    )
)

val_evaluator = dict(
    ann_file=data_root + 'annotations/instances_val.json',
    classwise=True,
)

eval_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'),
    ),
]

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_test.json',
        data_prefix=dict(img='images/test/'),
        test_mode=True,
        pipeline=eval_pipeline,
        backend_args=None,
    ),
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_test.json',
    metric='bbox',
    classwise=True,
    format_only=False,
    backend_args=None,
)
test_cfg = dict(type='TestLoop')
load_from = None
resume = False
