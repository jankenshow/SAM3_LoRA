"""Inject low-rank deltas while keeping native SAM3 and torch attention."""

import logging
from dataclasses import dataclass

from torch import nn
from torch.nn.utils import parametrize

from .config import LoRAConfig
from .layers import LoRALinear, WeightLoRA, named_lora_layers

LOG = logging.getLogger(__name__)
COMPONENTS = {
    "apply_to_vision_encoder": ("vision_encoder", "vision_backbone"),
    "apply_to_text_encoder": ("text_encoder", "language_backbone"),
    "apply_to_geometry_encoder": ("geometry_encoder",),
    "apply_to_detr_encoder": ("detr_encoder", "transformer.encoder"),
    "apply_to_detr_decoder": ("detr_decoder", "transformer.decoder"),
    "apply_to_scoring_head": ("dot_prod_scoring",),
    "apply_to_mask_decoder": ("segmentation_head", "mask_decoder"),
}


@dataclass(frozen=True)
class InjectionReport:
    attention_modules: tuple[str, ...]
    linear_modules: tuple[str, ...]


class AdapterInjector:
    def __init__(self, config: LoRAConfig):
        self.config = config

    def includes_component(self, name):
        return all(
            getattr(self.config, flag) or not any(f".{part}." in f".{name}." for part in names)
            for flag, names in COMPONENTS.items()
        )

    def includes_linear(self, name):
        leaf = name.rsplit(".", 1)[-1]
        return self.includes_component(name) and any(
            target == "all" or target in leaf for target in self.config.target_modules
        )

    @staticmethod
    def replace(model, name, module):
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf, module)

    def register(self, module, attr, projections, selected):
        weight = getattr(module, attr)
        transform = WeightLoRA(weight, projections, selected, self.config)
        parametrize.register_parametrization(module, attr, transform)

    def apply(self, model):
        if any(isinstance(m, (LoRALinear, WeightLoRA)) for m in model.modules()):
            raise ValueError("Model already contains LoRA; do not inject twice")
        attentions, linears = [], []
        qkv = ("q_proj", "k_proj", "v_proj")
        attention_outputs = set()
        modules = list(model.named_modules())
        model.requires_grad_(False)
        for name, module in modules:
            if not self.includes_component(name):
                continue
            # Both torch and SAM3 expose this layout. SAM3 is not a torch MHA subclass.
            if not (
                hasattr(module, "in_proj_weight")
                and isinstance(getattr(module, "out_proj", None), nn.Linear)
            ):
                continue
            prefix = name + "." if name else ""
            selected = [p for p in qkv if self.includes_linear(prefix + p)]
            output_name = prefix + "out_proj"
            if not selected and not self.includes_linear(output_name):
                continue
            if selected:
                if module.in_proj_weight is None:
                    for proj in selected:
                        self.register(module, proj + "_weight", (proj,), (proj,))
                else:
                    self.register(module, "in_proj_weight", qkv, selected)
            linears.extend(prefix + proj for proj in selected)
            attention_outputs.add(output_name)
            if self.includes_linear(output_name):
                self.register(module.out_proj, "weight", ("weight",), ("weight",))
                linears.append(output_name)
            attentions.append(name)
        for name, module in modules:
            if (
                not isinstance(module, nn.Linear)
                or name in attention_outputs
                or not self.includes_linear(name)
            ):
                continue
            if self.config.dropout and name:
                # Keep token-wise input dropout for ordinary Linear forwards.
                wrapped = LoRALinear(
                    module, self.config.rank, self.config.alpha, self.config.dropout
                )
                self.replace(model, name, wrapped.train(module.training))
            else:
                self.register(module, "weight", ("weight",), ("weight",))
            linears.append(name)
        if not linears:
            raise ValueError("No LoRA targets matched; inspect target_modules and component flags")
        model.sam3_lora_report = InjectionReport(tuple(attentions), tuple(linears))
        LOG.info(
            "Adapted %d projections, including %d attention modules", len(linears), len(attentions)
        )
        return model


def apply_lora_to_model(model, config):
    return AdapterInjector(config).apply(model)


def get_lora_parameters(model):
    return [p for _, layer in named_lora_layers(model) for p in layer.parameters()]


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percentage": 100 * trainable / total if total else 0.0,
    }
