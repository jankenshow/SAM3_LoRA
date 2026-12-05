"""Adapter-only checkpoints with preflight validation before changing a model."""

import os
import tempfile
from pathlib import Path

import torch

from .layers import named_lora_layers


def _adapter_parameters(model):
    return {
        f"{name}.lora.{key}": value
        for name, layer in named_lora_layers(model)
        for key, value in layer.named_parameters()
    }


def adapter_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in _adapter_parameters(model).items()}


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_lora_weights(model, path):
    atomic_torch_save(adapter_state_dict(model), path)


def load_adapter_state(model, state):
    expected = _adapter_parameters(model)
    if set(state) != set(expected):
        raise ValueError(
            f"Adapter keys differ: missing={sorted(set(expected) - set(state))}, unexpected={sorted(set(state) - set(expected))}"
        )
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            raise ValueError(f"Adapter shape mismatch at {key}")
    with torch.no_grad():
        for key, parameter in expected.items():
            parameter.copy_(state[key])


def load_lora_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    load_adapter_state(model, state)
