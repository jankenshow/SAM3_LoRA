"""Shared presence scoring, mask NMS, and geometry for inference/evaluation."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sam3_lora.data.transforms import cxcywh_to_xyxy


@dataclass(frozen=True)
class Prediction:
    boxes: torch.Tensor  # normalized cxcywh, never silently treated as xyxy
    scores: torch.Tensor
    masks: torch.Tensor  # boolean, requested output resolution


def joint_scores(logits, presence=None):
    scores = logits.float().sigmoid()
    if scores.ndim > 1:
        scores = scores.amax(dim=-1)
    if presence is not None:
        scores = scores * presence.float().sigmoid().reshape(-1)[0]
    return scores


def mask_nms(masks, scores, threshold):
    if not len(scores):
        return torch.empty(0, dtype=torch.long, device=scores.device)
    flat = masks.flatten(1).float()
    intersection = flat @ flat.T
    area = flat.sum(1)
    iou = intersection / (area[:, None] + area[None, :] - intersection).clamp_min(1)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        index = order[0]
        keep.append(index)
        order = order[1:][iou[index, order[1:]] <= threshold]
    return torch.stack(keep)


def binary_masks(logits, size):
    if size is None or tuple(logits.shape[-2:]) == tuple(size):
        return logits > 0
    masks = torch.empty((len(logits), *size), dtype=torch.bool, device=logits.device)
    for index, mask in enumerate(logits):
        # Upsample one logit plane at a time so HD frames fit in memory.
        plane = F.interpolate(
            mask[None, None].float(), size=size, mode="bilinear", align_corners=False
        )
        masks[index] = plane[0, 0] > 0
    return masks


@torch.no_grad()
def postprocess(
    logits,
    boxes,
    masks,
    *,
    presence=None,
    output_size=None,
    threshold=0.3,
    nms_iou=0.7,
    max_detections=100,
    merge=False,
    merge_iou=0.15,
    merge_dilate=0,
):
    if not 0 <= threshold <= 1 or not 0 <= nms_iou <= 1:
        raise ValueError("Score and NMS thresholds must be in [0, 1]")
    scores = joint_scores(logits, presence)
    keep = scores > threshold
    scores, boxes, masks = scores[keep], boxes[keep], masks[keep]
    if merge:
        from sam3_lora.evaluation.masks import merge_overlapping_masks

        masks, scores, boxes = merge_overlapping_masks(
            binary_masks(masks, output_size).cpu(),
            scores.cpu(),
            boxes.cpu(),
            iou_threshold=merge_iou,
            dilate=merge_dilate,
        )
        selected = scores.argsort(descending=True)
    else:
        selected = mask_nms(masks > 0, scores, nms_iou)
    if max_detections > 0:
        selected = selected[:max_detections]
    masks = masks[selected] if merge else binary_masks(masks[selected], output_size)
    return Prediction(
        boxes[selected].detach().cpu(),
        scores[selected].detach().cpu(),
        masks.detach().cpu(),
    )


def pixel_output(prediction, original_size):
    height, width = original_size
    boxes = cxcywh_to_xyxy(prediction.boxes) * torch.tensor([width, height, width, height])
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    if tuple(prediction.masks.shape[-2:]) == (height, width):
        return boxes, prediction.masks
    masks = (
        F.interpolate(prediction.masks[:, None].float(), size=(height, width), mode="nearest")[
            :, 0
        ].bool()
        if len(boxes)
        else torch.empty((0, height, width), dtype=torch.bool)
    )
    return boxes, masks
