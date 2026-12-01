import torch
import torch.nn as nn
from mmdet.registry import MODELS
from mmdet.models.losses.utils import weight_reduce_loss


def _bbox_focaler_iou(box1, box2, xywh=False, diou=True, eps=1e-7, d=0.0, u=0.95):
    """Compute Focaler-IoU / Focaler-DIoU similarity (higher is better)."""
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 * 0.5, h1 * 0.5, w2 * 0.5, h2 * 0.5
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
        w1, h1 = w1.clamp(min=0) + eps, h1.clamp(min=0) + eps
        w2, h2 = w2.clamp(min=0) + eps, h2.clamp(min=0) + eps
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1 = (b1_x2 - b1_x1).clamp(min=0) + eps
        h1 = (b1_y2 - b1_y1).clamp(min=0) + eps
        w2 = (b2_x2 - b2_x1).clamp(min=0) + eps
        h2 = (b2_y2 - b2_y1).clamp(min=0) + eps

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(min=0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp(min=0)

    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    focaler_iou = ((iou - d) / (u - d)).clamp(0.0, 1.0)

    if diou:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
        c2 = cw ** 2 + ch ** 2 + eps
        rho2 = (
            (b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2
            + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2
        ) * 0.25
        return (focaler_iou - rho2 / c2).squeeze(-1)

    return focaler_iou.squeeze(-1)


@MODELS.register_module()
class FocalerDIoULoss(nn.Module):
    """Focaler-DIoU bounding box regression loss (Zhang & Zhang, 2024).

    L_Focaler-DIoU = L_DIoU + IoU - IoU^focaler = 1 - IoU^focaler + rho^2 / c^2.

    Args:
        d (float): Lower bound of linear IoU interval mapping (default: 0.0).
        u (float): Upper bound of linear IoU interval mapping (default: 0.95).
        eps (float): Numerical stability constant.
        reduction (str): 'none', 'mean', or 'sum'.
        loss_weight (float): Scalar weight applied to the reduced loss.
    """

    def __init__(self, d=0.0, u=0.95, eps=1e-7, reduction='mean', loss_weight=1.0):
        super().__init__()
        assert 0.0 <= d < u <= 1.0, f'Require 0 <= d < u <= 1, got d={d}, u={u}'
        self.d = float(d)
        self.u = float(u)
        self.eps = float(eps)
        self.reduction = reduction
        self.loss_weight = float(loss_weight)

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, **kwargs):
        if weight is not None and not torch.any(weight > 0):
            return (pred * weight).sum()
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction

        loss = 1.0 - _bbox_focaler_iou(
            pred, target, xywh=False, diou=True, eps=self.eps, d=self.d, u=self.u
        )

        if weight is not None and weight.dim() > 1:
            weight = weight.mean(-1)

        loss = weight_reduce_loss(loss, weight=weight, reduction=reduction, avg_factor=avg_factor)
        return self.loss_weight * loss
