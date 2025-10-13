# my_model/losses/focaler_diou_loss.py

import torch
import torch.nn as nn
import math
from mmdet.registry import MODELS
from mmdet.models.losses.utils import weight_reduce_loss

def _bbox_focaler_iou(box1, box2, xywh=True, DIoU=False, eps=1e-7, d=0.0, u=0.95):
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp_(0)

    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    iou = ((iou - d) / (u - d)).clamp(0, 1)
    
    if DIoU:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
        c2 = cw ** 2 + ch ** 2 + eps
        rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
        return iou - rho2 / c2
    
    return iou

@MODELS.register_module()
class FocalerDIoULoss(nn.Module):
    def __init__(self, d=0.0, u=0.95, eps=1e-7, reduction='mean', loss_weight=1.0):
        super().__init__()
        self.d = d
        self.u = u
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, **kwargs):
        if weight is not None and not torch.any(weight > 0):
            return (pred * weight).sum()
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (reduction_override if reduction_override else self.reduction)

        loss = 1.0 - _bbox_focaler_iou(
            pred,
            target,
            xywh=False,
            DIoU=True,
            eps=self.eps,
            d=self.d,
            u=self.u
        )
        
        if weight is not None and weight.dim() > 1:
            weight = weight.mean(-1)
        
        loss = weight_reduce_loss(
            loss, weight=weight, reduction=reduction, avg_factor=avg_factor)

        return self.loss_weight * loss