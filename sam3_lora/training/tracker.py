"""Supervise mask propagation from a known instance in the preceding frame."""

import torch
import torch.nn.functional as F
from torch import nn

from sam3_lora.utils.tensors import move_to_device


def tracking_loss(logits, quality, presence, masks):
    # Supervise the best candidate and teach the IoU head to rank every candidate.
    logits = logits.float()
    target = F.interpolate(masks.float(), size=logits.shape[-2:], mode="area")
    target = target.expand_as(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((-2, -1))
    scores = logits.sigmoid()
    overlap = (scores * target).sum((-2, -1))
    dice = 1 - (2 * overlap + 1) / (scores.sum((-2, -1)) + target.sum((-2, -1)) + 1)
    mask_loss = (bce + dice).amin(dim=1).mean()
    predicted, expected = logits.detach() > 0, target > 0.5
    intersection = (predicted & expected).sum((-2, -1))
    union = (predicted | expected).sum((-2, -1))
    iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
    visible = masks.flatten(1).any(1).float()
    return (
        mask_loss
        + F.mse_loss(quality.float(), iou)
        + F.binary_cross_entropy_with_logits(presence.flatten().float(), visible)
    )


class TrackerTrainingObjective(nn.Module):
    """Keep both forward paths inside one DDP call and checkpoint the native model."""

    def __init__(self, video, device, detector_loss=None):
        super().__init__()
        self.video = video
        self.device = device
        self.detector_loss = detector_loss
        # These training policies are read by the official tracker but are not
        # initialized by its inference-oriented builder. The seed mask is known.
        video.tracker.teacher_force_obj_scores_for_mem = True
        video.tracker.prob_to_dropout_spatial_mem = 0.0
        if detector_loss is not None:
            video.detector.matcher = detector_loss.matcher
            video.detector.supervise_joint_box_scores = False

    @property
    def backbone(self):
        return self.video.detector.backbone

    def _prepare_tracker_features(self, features):
        tracker = self.video.tracker
        pyramid = list(features["backbone_fpn"])
        pyramid[0] = tracker.sam_mask_decoder.conv_s0(pyramid[0])
        pyramid[1] = tracker.sam_mask_decoder.conv_s1(pyramid[1])
        _, vision, position, sizes = tracker._prepare_backbone_features(
            {**features, "backbone_fpn": pyramid}
        )
        return vision, position, sizes, pyramid[:2]

    def forward(self, batch):
        batch = move_to_device(batch, self.device)
        tracker = self.video.tracker
        ref = batch["reference"]
        vision, pos, sizes, _ = self._prepare_tracker_features(
            self.backbone.forward_image(ref)["sam2_backbone_out"]
        )
        memory = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        memory["cond_frame_outputs"][0] = tracker.track_step(
            frame_idx=0,
            is_init_cond_frame=True,
            current_vision_feats=vision,
            current_vision_pos_embeds=pos,
            feat_sizes=sizes,
            image=ref,
            point_inputs=None,
            mask_inputs=batch["seed_mask"],
            output_dict=memory,
            num_frames=2,
        )

        if self.detector_loss is not None:
            detector_loss, features = self.detector_loss(
                self.video.detector, batch, return_tracker_features=True
            )
        else:
            features = self.backbone.forward_image(batch["current"])["sam2_backbone_out"]
        vision, pos, sizes, high_res = self._prepare_tracker_features(features)
        fused = tracker._prepare_memory_conditioned_features(
            frame_idx=1,
            is_init_cond_frame=False,
            current_vision_feats=vision[-1:],
            current_vision_pos_embeds=pos[-1:],
            feat_sizes=sizes[-1:],
            output_dict=memory,
            num_frames=2,
        )
        # The predictor suppresses masks when the presence logit is negative.
        # Train on the raw mask logits so missed objects still supply gradients.
        batch_size = len(ref)
        coords = ref.new_zeros((batch_size, 1, 2))
        labels = torch.full((batch_size, 1), -1, dtype=torch.int32, device=ref.device)
        sparse, dense = tracker.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        logits, quality, _, presence = tracker.sam_mask_decoder(
            image_embeddings=fused,
            image_pe=tracker.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
            repeat_image=False,
            high_res_features=high_res,
        )
        loss = tracking_loss(logits, quality, presence, batch["target_mask"])
        if self.detector_loss is not None:
            loss = loss + detector_loss
        return loss
