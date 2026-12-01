import torch


def _nms_mmcv(boxes, scores, iou_thr):
    """Try mmcv NMS; return None if unavailable."""
    try:
        from mmcv.ops import nms as mmcv_nms  # mmcv >= 2.0
        dets, keep = mmcv_nms(boxes, scores, iou_thr)
        return dets[:, :4], dets[:, 4], keep
    except Exception:
        return None


def _nms_torchvision(boxes, scores, iou_thr):
    """Fallback to torchvision NMS."""
    from torchvision.ops import nms as tv_nms
    keep = tv_nms(boxes, scores, iou_thr)
    return boxes[keep], scores[keep], keep


def _nms_pure_torch(boxes, scores, iou_thr):
    """Pure PyTorch NMS fallback when neither mmcv nor torchvision ops are available."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        area_i = (boxes[i, 2] - boxes[i, 0]).clamp(min=0) * (boxes[i, 3] - boxes[i, 1]).clamp(min=0)
        area_r = (boxes[rest, 2] - boxes[rest, 0]).clamp(min=0) * (boxes[rest, 3] - boxes[rest, 1]).clamp(min=0)
        iou = inter / (area_i + area_r - inter + 1e-7)
        order = rest[iou <= iou_thr]
    keep_t = torch.tensor(keep, device=boxes.device, dtype=torch.long)
    return boxes[keep_t], scores[keep_t], keep_t


def batched_nms(bboxes, scores, labels, nms_cfg):
    if bboxes.numel() == 0:
        return bboxes, scores, bboxes.new_zeros((0,), dtype=torch.long)

    iou_thr = float(nms_cfg.get('iou_threshold', 0.7))
    max_coord = bboxes.max()
    offsets = labels.to(bboxes) * (max_coord + 1.0)
    boxes_for_nms = bboxes + offsets[:, None]

    out = _nms_mmcv(boxes_for_nms, scores, iou_thr)
    if out is None:
        try:
            _, scores_keep, keep = _nms_torchvision(boxes_for_nms, scores, iou_thr)
        except Exception:
            _, scores_keep, keep = _nms_pure_torch(boxes_for_nms, scores, iou_thr)
    else:
        _, scores_keep, keep = out

    return bboxes[keep], scores_keep, keep


def multiclass_nms(
    bboxes,
    scores,
    score_thr: float = 0.001,
    nms_cfg: dict = None,
    max_num: int = 300,
):
    """Class-aware NMS returning (dets[K, 5], labels[K])."""
    assert bboxes.dim() == 2 and bboxes.size(1) == 4, 'bboxes must be (N, 4)'
    assert scores.dim() == 2, 'scores must be (N, C)'

    _, num_classes = scores.shape
    if nms_cfg is None:
        nms_cfg = dict(type='nms', iou_threshold=0.7)

    scores_flat = scores.reshape(-1)
    valid_mask = scores_flat > float(score_thr)
    if not valid_mask.any():
        return bboxes.new_zeros((0, 5)), bboxes.new_zeros((0,), dtype=torch.long)

    inds = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
    box_inds = (inds // num_classes).to(torch.long)
    cls_inds = (inds % num_classes).to(torch.long)

    scores_keep = scores_flat[valid_mask]
    bboxes_keep = bboxes[box_inds]
    labels_keep = cls_inds

    bboxes_nms, scores_nms, keep = batched_nms(
        bboxes_keep, scores_keep, labels_keep, nms_cfg
    )

    dets = torch.cat([bboxes_nms, scores_nms[:, None]], dim=1)
    labels_out = labels_keep[keep]

    if max_num > 0 and dets.size(0) > max_num:
        topk = torch.topk(dets[:, -1], k=max_num, dim=0).indices
        dets = dets[topk]
        labels_out = labels_out[topk]

    return dets, labels_out.to(torch.long)
