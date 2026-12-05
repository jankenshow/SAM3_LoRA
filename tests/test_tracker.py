import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn.functional as F
from torch import nn

from sam3_lora.adapters import (
    LoRAConfig,
    adapter_state_dict,
    apply_lora_to_model,
    load_adapter_state,
    merge_lora_linears,
    save_lora_weights,
)
from sam3_lora.cli.commands import merge_command
from sam3_lora.data.dataset import COCOSegmentDataset
from sam3_lora.data.tracking import TrackingPairs, collate_tracking_pairs
from sam3_lora.modeling import build_adapted_model
from sam3_lora.training.runner import TrainingApplication
from sam3_lora.training.tracker import TrackerTrainingObjective
from tests.helpers import make_video_coco
from tests.runtime_fixtures import lightweight_vendor


class TinyBackbone(nn.Module):
    def forward_image(self, images):
        gray = images.mean(dim=1, keepdim=True)
        features = [F.adaptive_avg_pool2d(gray, size).expand(-1, 32, -1, -1) for size in (8, 4, 2)]
        return {"sam2_backbone_out": {"backbone_fpn": features}}


class TinyTracker(nn.Module):
    """Use native tracker attention and mask heads on a 2x2 feature grid."""

    def __init__(self):
        super().__init__()
        from sam3.sam import MaskDecoder, PromptEncoder, TwoWayTransformer
        from sam3.sam.transformer import RoPEAttention

        self.transformer = RoPEAttention(embedding_dim=32, num_heads=1, feat_sizes=(2, 2))
        self.sam_mask_decoder = MaskDecoder(
            transformer_dim=32,
            transformer=TwoWayTransformer(1, 32, 2, 64),
            use_high_res_features=True,
            pred_obj_scores=True,
            iou_prediction_use_sigmoid=True,
        )
        self.sam_prompt_encoder = PromptEncoder(32, (2, 2), (32, 32), 16)

    def _prepare_backbone_features(self, features):
        pyramid = features["backbone_fpn"]
        vision = [level.flatten(2).permute(2, 0, 1) for level in pyramid]
        return (
            features,
            vision,
            [torch.zeros_like(v) for v in vision],
            [v.shape[-2:] for v in pyramid],
        )

    def track_step(self, *, current_vision_feats, mask_inputs, **kwargs):
        mask = F.adaptive_avg_pool2d(mask_inputs.float(), 2).flatten(2).permute(2, 0, 1)
        return {"memory": current_vision_feats[-1] * mask}

    def _prepare_memory_conditioned_features(self, *, current_vision_feats, output_dict, **kwargs):
        features = current_vision_feats[-1].transpose(0, 1)
        memory = output_dict["cond_frame_outputs"][0]["memory"].transpose(0, 1)
        fused = self.transformer(features, memory, memory)
        return fused.transpose(1, 2).reshape(-1, 32, 2, 2)


class TrackerTests(unittest.TestCase):
    def test_merge_command_exports_native_video_checkpoint(self):
        base = nn.Module()
        base.detector = nn.Module()
        base.detector.q_proj = nn.Linear(2, 2)
        base.tracker = nn.Module()
        base.tracker.transformer = nn.Module()
        base.tracker.transformer.q_proj = nn.Linear(2, 2)
        base.tracker.bf16_context = MagicMock()
        builders = ModuleType("sam3.model_builder")
        builders.build_sam3_image_model = Mock(side_effect=AssertionError)
        builders.build_sam3_video_model = Mock(side_effect=lambda **kw: copy.deepcopy(base))
        builders.download_ckpt_from_hf = Mock(side_effect=AssertionError)
        vitdet = ModuleType("sam3.model.vitdet")
        vitdet.Mlp = type("Mlp", (nn.Module,), {})
        with (
            lightweight_vendor(),
            patch.dict(sys.modules, {builders.__name__: builders, vitdet.__name__: vitdet}),
            tempfile.TemporaryDirectory() as folder,
        ):
            root = Path(folder)
            checkpoint = root / "sam3.pt"
            torch.save({"model": base.state_dict()}, checkpoint)
            config = {
                "model": {"checkpoint_path": str(checkpoint), "bpe_path": "unused"},
                "lora": {"scope": "tracker", "target_modules": ["q_proj"]},
            }
            adapted = build_adapted_model(config)
            with torch.no_grad():
                for name, param in adapted.named_parameters():
                    if name.endswith("lora_B"):
                        param.fill_(1)
            weights = root / "adapter.pt"
            save_lora_weights(adapted, weights)
            args = SimpleNamespace(weights=str(weights), output=str(root / "merged.pt"))
            merge_command(args, config)
            original_detector = base.detector.q_proj.weight.detach().clone()
            base.load_state_dict(torch.load(args.output, weights_only=True), strict=True)
            torch.testing.assert_close(base.detector.q_proj.weight, original_detector)
            x = torch.randn(2, 2)
            torch.testing.assert_close(
                base.tracker.transformer.q_proj(x), adapted.tracker.transformer.q_proj(x)
            )
            torch.save(base.detector.state_dict(), checkpoint)
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                build_adapted_model(config)

    def test_tracker_only_trainer_resume_uses_native_keys(self):
        with lightweight_vendor(), tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid"):
                make_video_coco(root / split)
            config = {
                "lora": {"scope": "tracker", "rank": 2, "target_modules": ["q_proj", "v_proj"]},
                "training": {"data_dir": folder, "batch_size": 2, "num_epochs": 1},
                "output": {"output_dir": str(root / "out")},
            }

            def build(config, device):
                model = nn.Module()
                model.tracker = TinyTracker()
                model.detector = nn.Module()
                model.detector.backbone = TinyBackbone()
                return apply_lora_to_model(model, LoRAConfig.from_mapping(config["lora"]))

            app = TrainingApplication(
                config,
                model_factory=build,
                loss_factory=Mock(side_effect=AssertionError),
                dataset_factory=lambda cfg, directory, split: COCOSegmentDataset(
                    directory, split, resolution=32
                ),
            )
            self.assertEqual(app.run("cpu")["optimizer_steps"], 1)
            state = torch.load(root / "out/last_lora_weights.pt", weights_only=True)
            self.assertTrue(state and all(k.startswith("tracker.") for k in state))
            config["training"]["num_epochs"] = 2
            self.assertEqual(app.run("cpu", root / "out/training_state.pt")["optimizer_steps"], 2)

    def test_pair_identity_absence_and_video_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            data = make_video_coco(folder)

            def pairs():
                return TrackingPairs(COCOSegmentDataset(folder, "", resolution=32, document=data))

            dataset = pairs()
            self.assertEqual(len(dataset), 2)
            batch = collate_tracking_pairs([dataset[0], dataset[1]])
            self.assertEqual(batch["seed_mask"].shape, (2, 1, 32, 32))
            self.assertEqual(batch["target_mask"].flatten(1).any(1).tolist(), [True, False])
            data["images"][1]["video_id"] = 2
            with self.assertRaisesRegex(ValueError, "consecutive"):
                pairs()
            data["images"][1]["video_id"] = 1
            data["images"][1]["frame_id"] = 0
            with self.assertRaisesRegex(ValueError, "Duplicate frame"):
                pairs()
            data["images"][1]["frame_id"] = 1
            del data["annotations"][0]["track_id"]
            with self.assertRaisesRegex(ValueError, "track_id"):
                pairs()

    def test_scope_filters_and_preflight(self):
        model = nn.Module()
        model.detector = nn.Module()
        model.detector.attn = nn.MultiheadAttention(8, 2)
        model.tracker = nn.Module()
        model.tracker.transformer = nn.Module()
        model.tracker.transformer.q_proj = nn.Linear(8, 8)
        model.tracker.sam_mask_decoder = nn.Module()
        model.tracker.sam_mask_decoder.q_proj = nn.Linear(8, 8)
        expected = {
            "detector": {"detector.attn.q_proj"},
            "tracker": {"tracker.transformer.q_proj"},
            "both": {"detector.attn.q_proj", "tracker.transformer.q_proj"},
        }
        for scope, names in expected.items():
            with self.subTest(scope=scope):
                config = LoRAConfig(
                    scope=scope, target_modules=("q_proj",), tracker_components=("transformer",)
                )
                tuned = apply_lora_to_model(copy.deepcopy(model), config)
                self.assertEqual(set(tuned.sam3_lora_report.linear_modules), names)
        with self.assertRaisesRegex(ValueError, "tracker"):
            apply_lora_to_model(model, LoRAConfig(scope="both", target_modules=("k_proj",)))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_temporal_gradient_checkpoint_and_merge(self):
        torch.manual_seed(4)
        with lightweight_vendor(), tempfile.TemporaryDirectory() as folder:
            make_video_coco(folder)
            pairs = TrackingPairs(COCOSegmentDataset(folder, "", resolution=32))
            batch = collate_tracking_pairs([pairs[0], pairs[1]], with_detector=True)
            video = nn.Module()
            video.tracker = TinyTracker()
            video.detector = nn.Module()
            video.detector.backbone = TinyBackbone()
            video.detector.q_proj = nn.Linear(1, 1)
            base = copy.deepcopy(video)
            config = LoRAConfig(scope="both", target_modules=("q_proj", "v_proj"))
            apply_lora_to_model(video, config)

            def detector_loss(detector, batch, *, return_tracker_features):
                self.assertTrue(return_tracker_features)
                images = batch["input"].img_batch
                loss = detector.q_proj(images.mean().reshape(1, 1)).square().sum()
                return loss, detector.backbone.forward_image(images)["sam2_backbone_out"]

            detector_loss.matcher = Mock()
            objective = TrackerTrainingObjective(video, "cpu", detector_loss)
            optimizer = torch.optim.SGD(video.parameters(), lr=0.1)
            objective(batch).backward()
            optimizer.step()
            state = adapter_state_dict(video)
            for branch in ("tracker.transformer.", "tracker.sam_mask_decoder.", "detector."):
                self.assertTrue(
                    any(
                        v.any()
                        for k, v in state.items()
                        if k.startswith(branch) and k.endswith("lora_B")
                    ),
                    branch,
                )
            restored = apply_lora_to_model(copy.deepcopy(base), config)
            load_adapter_state(restored, state)
            other = TrackerTrainingObjective(restored, "cpu", detector_loss).eval()
            with torch.no_grad():
                expected = objective.eval()(batch)
                torch.testing.assert_close(other(batch), expected)
                merge_lora_linears(restored)
                torch.testing.assert_close(other(batch), expected)
            base.load_state_dict(restored.state_dict(), strict=True)
