"""The only boundary that imports the vendored SAM3 model or downloads weights."""

import sys
from pathlib import Path
from types import MethodType

from .adapters.config import LoRAConfig
from .config import PROJECT_ROOT


def ensure_sam3_path():
    repository = PROJECT_ROOT / "vendor" / "sam3"
    if (repository / "sam3" / "__init__.py").is_file():
        if str(repository) not in sys.path:
            sys.path.insert(0, str(repository))
    elif repository.exists() or (PROJECT_ROOT / ".gitmodules").is_file():
        raise FileNotFoundError(
            "SAM3 submodule is not initialized. Run: git submodule update --init --recursive"
        )


def find_bpe_path(package_file):
    """Resolve the vocabulary in an official checkout or an installed wheel."""
    package = Path(package_file).parent
    filename = "bpe_simple_vocab_16e6.txt.gz"
    for candidate in (package / "assets" / filename, package.parent / "assets" / filename):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "SAM3 BPE vocabulary is missing; initialize the submodule or set model.bpe_path"
    )


def _vit_mlp_forward(self, x):
    import torch

    # Upstream addmm_act detaches fc1 and forces bf16 even in fp32 inference.
    if (
        not torch.is_grad_enabled()
        and x.device.type == "cuda"
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        from sam3.model.vitdet import Mlp

        return Mlp.forward(self, x)
    x = self.drop1(self.act(self.fc1(x)))
    return self.drop2(self.fc2(self.norm(x)))


def build_model(config, device="cpu", *, inference=False):
    scope = LoRAConfig.from_mapping(config.get("lora", {})).scope
    model_config = config.get("model", {})
    checkpoint = model_config.get("checkpoint_path")
    allow_download = model_config.get("allow_download", False)
    if not checkpoint and not allow_download:
        raise ValueError(
            "Set model.checkpoint_path to local sam3.pt or explicitly enable model.allow_download"
        )
    if checkpoint and not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    ensure_sam3_path()
    import sam3
    from sam3.model.vitdet import Mlp
    from sam3.model_builder import build_sam3_image_model

    bpe = model_config.get("bpe_path") or find_bpe_path(sam3.__file__)
    if scope == "detector":
        model = build_sam3_image_model(
            device=str(device),
            compile=False,
            checkpoint_path=checkpoint,
            load_from_HF=allow_download,
            eval_mode=inference,
            bpe_path=bpe,
        )
    else:
        import torch
        from sam3.model_builder import build_sam3_video_model, download_ckpt_from_hf

        checkpoint = checkpoint or download_ckpt_from_hf()
        model = build_sam3_video_model(device="cpu", bpe_path=bpe, load_from_HF=False)
        # The upstream predictor enters a process-wide bf16 context in its constructor.
        # Restore the caller's precision before loading weights or running our epoch engine.
        model.tracker.bf16_context.__exit__(None, None, None)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state), strict=True)
        del state
        model.to(device).train(not inference)

    for module in model.modules():
        if isinstance(module, Mlp):
            module.forward = MethodType(_vit_mlp_forward, module)
    return model


def build_adapted_model(config, device="cpu", *, inference=False, weights=None):
    from .adapters import apply_lora_to_model, load_lora_weights

    model = build_model(config, device, inference=inference)
    apply_lora_to_model(model, LoRAConfig.from_mapping(config["lora"], inference=inference))
    if weights:
        load_lora_weights(model, weights)
    model.to(device)
    return model.eval() if inference else model.train()
