import torch
import torch.nn as nn

from mmengine.structures import InstanceData
from mmdet.registry import MODELS, TASK_UTILS
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from mmdet.models.utils import multi_apply
from mmdet.models.task_modules.prior_generators import MlvlPointGenerator

from ..layers.utils import multiclass_nms
from ..layers.custom_modules import Conv


def _cfg_get(cfg, key, default=None):
    """Safely read key from dict, ConfigDict, or attribute-based config object."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


@MODELS.register_module()
class EfficientDecoder(BaseDenseHead):
    """Lightweight grouped-convolution detection head with BCE and Focaler-DIoU.

    Args:
        num_classes (int): Number of foreground object categories.
        in_channels (list[int]): Input channel counts per pyramid level (default: [64, 64, 64]).
        reg_max (int): Maximum discrete distance bin for the distributional bounding-box representation (default: 16). This does not imply a separate Distribution Focal Loss term.
        strides (list[int]): Feature map strides matching neck outputs (default: [8, 16, 32]).
        train_cfg (dict, optional): Assigner and sampler configuration.
        test_cfg (dict, optional): NMS and score threshold configuration.
        loss_cls (dict): Sigmoid binary cross-entropy classification loss config.
        loss_bbox (dict): Bounding-box regression loss config (FocalerDIoULoss).
        init_cfg (dict, optional): Weight initialization config.
    """

    def __init__(
        self,
        num_classes,
        in_channels=(72, 72, 72),
        reg_max=16,
        strides=(8, 16, 32),
        train_cfg=None,
        test_cfg=None,
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='FocalerDIoULoss', d=0.0, u=0.95, loss_weight=2.0),
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        self.num_classes = int(num_classes)
        self.in_channels = list(in_channels)
        self.reg_max = int(reg_max)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.prior_generator = MlvlPointGenerator(list(strides))
        self.num_base_priors = self.prior_generator.num_base_priors[0]

        self.loss_cls = MODELS.build(loss_cls)
        self.loss_bbox = MODELS.build(loss_bbox)

        if self.train_cfg:
            self.assigner = TASK_UTILS.build(_cfg_get(self.train_cfg, 'assigner'))
            self.sampler = TASK_UTILS.build(
                _cfg_get(self.train_cfg, 'sampler'), default_args=dict(context=self)
            )

        self._init_layers()

    def _init_layers(self):
        r_bins = self.reg_max + 1
        self.stems = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        for c in self.in_channels:
            groups = max(1, c // 16)
            self.stems.append(
                nn.Sequential(
                    Conv(c, c, 3, g=groups),
                    Conv(c, c, 3, g=groups),
                )
            )
            self.reg_convs.append(nn.Conv2d(c, 4 * r_bins, 1))
            cls_conv = nn.Conv2d(c, self.num_classes, 1)
            if cls_conv.bias is not None:
                nn.init.constant_(cls_conv.bias, -4.595)
            self.cls_convs.append(cls_conv)

    def init_weights(self):
        super().init_weights()
        for reg_conv in self.reg_convs:
            if reg_conv.bias is not None:
                nn.init.constant_(reg_conv.bias, 1.0)
        for cls_conv in self.cls_convs:
            if cls_conv.bias is not None:
                nn.init.constant_(cls_conv.bias, -4.595)

    def forward(self, feats):
        cls_scores, reg_dist_preds = multi_apply(
            self.forward_single, feats, self.stems, self.reg_convs, self.cls_convs
        )
        return cls_scores, reg_dist_preds

    @staticmethod
    def forward_single(x, stem, reg_conv, cls_conv):
        x = stem(x)
        reg_dist_pred = reg_conv(x)
        cls_score = cls_conv(x)
        return cls_score, reg_dist_pred

    def loss_by_feat(
        self,
        cls_scores,
        reg_dist_preds,
        batch_gt_instances,
        batch_img_metas,
        batch_gt_instances_ignore=None,
    ):
        device = cls_scores[0].device
        num_imgs = len(batch_img_metas)
        r_bins = self.reg_max + 1

        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        mlvl_priors_pix = self.prior_generator.grid_priors(featmap_sizes, device=device)
        priors_pix = torch.cat(mlvl_priors_pix, dim=0).to(device)
        strides_tensor = torch.cat(
            [
                torch.full((len(p), 1), stride[0], device=device, dtype=torch.float32)
                for p, stride in zip(mlvl_priors_pix, self.prior_generator.strides)
            ],
            dim=0,
        )
        sum_n = priors_pix.size(0)

        flatten_cls = torch.cat(
            [cs.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_classes) for cs in cls_scores],
            dim=1,
        )
        flatten_regd = torch.cat(
            [rd.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4 * r_bins) for rd in reg_dist_preds],
            dim=1,
        )

        priors_pix_rep = priors_pix.unsqueeze(0).expand(num_imgs, sum_n, 2).reshape(-1, 2)
        strides_rep = strides_tensor.unsqueeze(0).expand(num_imgs, sum_n, 1).reshape(-1, 1)

        pred_xywh_pix = self._decode_bbox(
            priors_pix_rep, flatten_regd.reshape(-1, 4 * r_bins), strides_rep
        ).reshape(num_imgs, sum_n, 4)
        pred_xyxy_pix = self._xywh_to_xyxy(pred_xywh_pix)

        per_img_cls_for_assign = [flatten_cls[i].detach().sigmoid() for i in range(num_imgs)]
        per_img_pred_xyxy = [pred_xyxy_pix[i].detach() for i in range(num_imgs)]
        priors_pix_list = [priors_pix] * num_imgs
        strides_list = [strides_tensor] * num_imgs

        (labels_list, _, bbox_targets_list, pos_inds_list, _, _) = multi_apply(
            self._get_target_single,
            per_img_cls_for_assign,
            priors_pix_list,
            strides_list,
            per_img_pred_xyxy,
            batch_gt_instances,
        )

        # Offset per-image positive indices into flattened batch dimension (B * sum_n)
        pos_inds_batch = [
            p + i * sum_n for i, p in enumerate(pos_inds_list) if p.numel() > 0
        ]
        pos_inds = (
            torch.cat(pos_inds_batch, dim=0)
            if len(pos_inds_batch) > 0
            else priors_pix.new_zeros((0,), dtype=torch.long)
        )

        labels = torch.cat(labels_list, dim=0)
        bbox_targets = torch.cat(bbox_targets_list, dim=0)
        pred_scores = flatten_cls.reshape(-1, self.num_classes)

        # BCE targets: one-hot positives and all-zero targets for background locations.
        cls_targets = pred_scores.new_zeros(pred_scores.shape)
        if pos_inds.numel() > 0:
            cls_targets[pos_inds, labels[pos_inds]] = 1.0

        # Normalize BCE by the number of locations to keep the dense classification loss stable.
        cls_avg_factor = max(int(pred_scores.numel()), 1)
        loss_cls = self.loss_cls(pred_scores, cls_targets, avg_factor=cls_avg_factor)

        if pos_inds.numel() == 0:
            zero = flatten_regd.sum() * 0.0
            return dict(loss_cls=loss_cls, loss_bbox=zero)

        pos_pred_xyxy = pred_xyxy_pix.reshape(-1, 4)[pos_inds]
        pos_tgt_xyxy = bbox_targets[pos_inds]
        num_pos_all = max(int(pos_inds.numel()), 1)
        loss_bbox = self.loss_bbox(pos_pred_xyxy, pos_tgt_xyxy, avg_factor=num_pos_all)

        return dict(loss_cls=loss_cls, loss_bbox=loss_bbox)

    def _get_target_single(self, cls_preds, priors_pix, strides, pred_xyxy, gt_instances):
        device = cls_preds.device
        sum_n = priors_pix.size(0)

        num_gt = len(getattr(gt_instances, 'bboxes', []))
        if num_gt == 0:
            labels = priors_pix.new_full((sum_n,), self.num_classes, dtype=torch.long)
            label_weights = priors_pix.new_zeros(sum_n)
            bbox_targets = priors_pix.new_zeros((sum_n, 4))
            empty_idx = priors_pix.new_zeros(0, dtype=torch.long)
            return labels, label_weights, bbox_targets, empty_idx, empty_idx, None

        scores_01 = cls_preds
        if scores_01.max() > 1 or scores_01.min() < 0:
            scores_01 = scores_01.sigmoid()

        if strides.dim() == 1:
            strides = strides.view(-1, 1)
        strides = strides.to(device=device, dtype=priors_pix.dtype)
        priors_with_stride = torch.cat([priors_pix, strides.repeat(1, 2)], dim=1)

        pred_instances = InstanceData()
        pred_instances.priors = priors_with_stride
        pred_instances.scores = scores_01
        pred_instances.bboxes = pred_xyxy

        gt_boxes_tensor = (
            gt_instances.bboxes.tensor
            if hasattr(gt_instances.bboxes, 'tensor')
            else gt_instances.bboxes
        )

        gt_instances_for_assign = InstanceData()
        gt_instances_for_assign.bboxes = gt_boxes_tensor
        gt_instances_for_assign.labels = gt_instances.labels

        assign_result = self.assigner.assign(
            pred_instances=pred_instances, gt_instances=gt_instances_for_assign
        )

        sampling_result = self.sampler.sample(
            assign_result, pred_instances, gt_instances_for_assign
        )

        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds

        labels = priors_pix.new_full((sum_n,), self.num_classes, dtype=torch.long)
        label_weights = priors_pix.new_zeros(sum_n)
        bbox_targets = priors_pix.new_zeros((sum_n, 4))

        if pos_inds.numel() > 0:
            labels[pos_inds] = sampling_result.pos_gt_labels
            label_weights[pos_inds] = 1.0
            pos_gt_b = sampling_result.pos_gt_bboxes
            pos_gt_xyxy = pos_gt_b.tensor if hasattr(pos_gt_b, 'tensor') else pos_gt_b
            bbox_targets[pos_inds] = pos_gt_xyxy

        return labels, label_weights, bbox_targets, pos_inds, neg_inds, sampling_result

    def predict_by_feat(
        self,
        cls_scores,
        reg_dist_preds,
        batch_img_metas,
        cfg=None,
        rescale=False,
        with_nms=True,
    ):
        num_levels = len(cls_scores)
        device = cls_scores[0].device
        r_bins = self.reg_max + 1

        featmap_sizes = [cs.shape[-2:] for cs in cls_scores]
        mlvl_priors_pix = self.prior_generator.grid_priors(featmap_sizes, device=device)
        priors_pix = torch.cat(mlvl_priors_pix, dim=0)
        strides = torch.cat(
            [
                torch.full((len(p), 1), s[0], device=device, dtype=torch.float32)
                for p, s in zip(mlvl_priors_pix, self.prior_generator.strides)
            ],
            dim=0,
        )

        test_cfg = self.test_cfg if cfg is None else cfg
        score_thr = float(_cfg_get(test_cfg, 'score_thr', 0.001))
        nms_pre = int(_cfg_get(test_cfg, 'nms_pre', 2000))
        max_per_img = int(_cfg_get(test_cfg, 'max_per_img', 300))
        nms_cfg = _cfg_get(test_cfg, 'nms', dict(type='nms', iou_threshold=0.7))

        results_list = []
        for img_id, img_meta in enumerate(batch_img_metas):
            cls_list = [cls_scores[i][img_id].detach() for i in range(num_levels)]
            reg_list = [reg_dist_preds[i][img_id].detach() for i in range(num_levels)]

            scores = torch.cat(
                [x.permute(1, 2, 0).reshape(-1, self.num_classes) for x in cls_list],
                dim=0,
            ).sigmoid()

            regd = torch.cat(
                [y.permute(1, 2, 0).reshape(-1, y.shape[0]) for y in reg_list],
                dim=0,
            )

            xywh_pix = self._decode_bbox(priors_pix, regd, strides)
            cxcy, wh = xywh_pix[:, :2], xywh_pix[:, 2:]
            xyxy = torch.cat([cxcy - 0.5 * wh, cxcy + 0.5 * wh], dim=1)

            keep_wh = wh.min(dim=1).values > 0.0
            if not keep_wh.any():
                results_list.append(
                    InstanceData(
                        bboxes=xyxy.new_zeros((0, 4)),
                        scores=xyxy.new_zeros((0,)),
                        labels=xyxy.new_zeros((0,), dtype=torch.long),
                    )
                )
                continue

            xyxy = xyxy[keep_wh]
            scores = scores[keep_wh]

            if nms_pre > 0 and xyxy.size(0) > nms_pre:
                max_per_box = scores.max(dim=1).values
                _, topk_inds = max_per_box.topk(nms_pre)
                xyxy = xyxy[topk_inds]
                scores = scores[topk_inds]

            if with_nms:
                dets, labels = multiclass_nms(
                    xyxy, scores, score_thr=score_thr, nms_cfg=nms_cfg, max_num=max_per_img
                )
            else:
                max_scores, labels = scores.max(dim=1)
                valid = max_scores > score_thr
                dets = torch.cat([xyxy[valid], max_scores[valid, None]], dim=1)
                labels = labels[valid]

            results = InstanceData()
            if dets.numel() == 0:
                results.bboxes = xyxy.new_zeros((0, 4))
                results.scores = xyxy.new_zeros((0,))
                results.labels = xyxy.new_zeros((0,), dtype=torch.long)
            else:
                bboxes = dets[:, :4].clone()
                if rescale:
                    sf = img_meta['scale_factor']
                    if not torch.is_tensor(sf):
                        sf = torch.tensor(sf, device=bboxes.device, dtype=bboxes.dtype)
                    else:
                        sf = sf.to(device=bboxes.device, dtype=bboxes.dtype)
                    if sf.numel() == 2:
                        sf = torch.stack([sf[0], sf[1], sf[0], sf[1]])
                    bboxes = bboxes / sf
                    h, w = img_meta['ori_shape'][:2]
                else:
                    h, w = img_meta['img_shape'][:2]
                bboxes[:, 0::2].clamp_(min=0.0, max=float(w))
                bboxes[:, 1::2].clamp_(min=0.0, max=float(h))
                results.bboxes = bboxes
                results.scores = dets[:, 4]
                results.labels = labels

            results_list.append(results)

        return results_list

    def _decode_bbox(self, priors_xy, reg_dist_preds, strides_tensor):
        r_bins = self.reg_max + 1
        dist = reg_dist_preds.view(-1, 4, r_bins).softmax(dim=2)
        proj = torch.arange(r_bins, device=reg_dist_preds.device, dtype=reg_dist_preds.dtype)
        ltrb_grid = torch.matmul(dist, proj)

        priors_xy_grid = priors_xy / strides_tensor
        cx_grid, cy_grid = priors_xy_grid.unbind(dim=-1)
        l_grid, t_grid, r_grid, b_grid = ltrb_grid.unbind(dim=-1)

        xyxy_grid = torch.stack(
            [cx_grid - l_grid, cy_grid - t_grid, cx_grid + r_grid, cy_grid + b_grid], dim=-1
        )
        return self._xyxy_to_xywh(xyxy_grid * strides_tensor)

    @staticmethod
    def _xywh_to_xyxy(xywh):
        x, y, w, h = xywh.unbind(-1)
        half_w, half_h = w * 0.5, h * 0.5
        return torch.stack([x - half_w, y - half_h, x + half_w, y + half_h], dim=-1)

    @staticmethod
    def _xyxy_to_xywh(xyxy):
        x1, y1, x2, y2 = xyxy.unbind(-1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        w = (x2 - x1).clamp(min=0.0)
        h = (y2 - y1).clamp(min=0.0)
        return torch.stack([cx, cy, w, h], dim=-1)

    @staticmethod
    def _bbox_iou(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        x1 = torch.maximum(b1[:, 0], b2[:, 0])
        y1 = torch.maximum(b1[:, 1], b2[:, 1])
        x2 = torch.minimum(b1[:, 2], b2[:, 2])
        y2 = torch.minimum(b1[:, 3], b2[:, 3])
        inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
        area1 = (b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0)
        area2 = (b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0)
        union = area1 + area2 - inter + eps
        return inter / union
