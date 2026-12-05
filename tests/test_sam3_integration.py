"""Opt-in regression for the official CUDA training path and its Triton loss."""

import os
import tempfile
import unittest
from pathlib import Path

import torch

from sam3_lora.adapters import get_lora_parameters
from sam3_lora.config import PROJECT_ROOT, load_config
from sam3_lora.data.bridge import collate_samples
from sam3_lora.data.dataset import COCOSegmentDataset
from sam3_lora.modeling import build_adapted_model
from sam3_lora.training.engine import EpochEngine
from sam3_lora.training.losses import SAM3LossStep
from sam3_lora.training.runner import TrainingApplication
from tests.helpers import make_coco, make_video_coco


@unittest.skipUnless(
    os.environ.get("SAM3_CHECKPOINT") and torch.cuda.is_available(),
    "requires CUDA and a local SAM3_CHECKPOINT",
)
class SAM3IntegrationTests(unittest.TestCase):
    def test_real_tracker_update_and_validation(self):
        config = load_config(PROJECT_ROOT / "configs/tracker_lora_config.yaml")
        config["model"]["checkpoint_path"] = os.environ["SAM3_CHECKPOINT"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid"):
                make_video_coco(root / split)
            config["training"].update(data_dir=folder, num_epochs=1)
            for scope in ("tracker", "both"):
                with self.subTest(scope=scope):
                    config["lora"].update(scope=scope, apply_to_vision_encoder=False)
                    output = root / scope
                    config["output"]["output_dir"] = str(output)
                    result = TrainingApplication(config).run("cuda")
                    self.assertEqual(result["optimizer_steps"], 2)
                    state = torch.load(
                        output / "best_lora_weights.pt", map_location="cpu", weights_only=True
                    )
                    updated = [k for k, v in state.items() if k.endswith("lora_B") and v.any()]
                    for part in ("tracker.transformer.", "tracker.sam_mask_decoder."):
                        self.assertTrue(any(k.startswith(part) for k in updated), part)
                    self.assertEqual(
                        any(k.startswith("detector.") for k in updated), scope == "both"
                    )

    def test_real_decoder_update_and_validation(self):
        torch.manual_seed(42)
        config = load_config(PROJECT_ROOT / "configs/minimal_lora_config.yaml")
        config["model"]["checkpoint_path"] = os.environ["SAM3_CHECKPOINT"]
        device = torch.device("cuda")
        model = build_adapted_model(config, device)
        optimizer = torch.optim.AdamW(get_lora_parameters(model), lr=1e-4)
        engine = EpochEngine(model, optimizer, SAM3LossStep(device), device, precision="bf16")
        with tempfile.TemporaryDirectory() as folder:
            make_coco(folder)
            dataset = COCOSegmentDataset(folder, split="", num_negatives=0)
            batch = collate_samples([dataset[0]])
            self.assertEqual(batch["input"].find_targets[0].num_boxes.tolist(), [1, 0])
            engine.run([batch], training=True)
            self.assertEqual(engine.optimizer_steps, 1)
            for name, p in model.named_parameters():
                if name.endswith("lora_B"):
                    self.assertTrue(p.detach().any().item(), name)
            engine.run([batch], training=False)
