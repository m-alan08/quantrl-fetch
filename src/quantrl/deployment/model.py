from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from quantrl.algos.bc import file_sha256
from quantrl.checkpoint import load_policy
from quantrl.deployment.artifacts import pack_nibbles as pack_nibbles
from quantrl.deployment.artifacts import read_bundle as read_bundle
from quantrl.deployment.artifacts import restore_normalizer as restore_normalizer
from quantrl.deployment.artifacts import unpack_nibbles as unpack_nibbles
from quantrl.quant.layers import QuantLinear
from quantrl.quant.quantizer import fake_quantize_weight, weight_scale


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def extract_policy(checkpoint: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    policy = load_policy(checkpoint)
    layers = []
    linear = [m for m in policy.actor.network if isinstance(m, nn.Linear)]
    for index, layer in enumerate(linear):
        last = index == len(linear) - 1
        count = policy.actor.action_dim if last else layer.out_features
        weight = layer.weight.detach()
        bits = layer.weight_bits if isinstance(layer, QuantLinear) else 32
        if bits not in (32, 2, 3, 4, 5, 6, 7, 8):
            raise ValueError("Deployment supports 2–8-bit and FP32 source weights")
        ws_tensor = (
            weight_scale(
                weight, bits, layer.per_channel_weights if isinstance(layer, QuantLinear) else False
            )
            if bits != 32
            else torch.ones((layer.out_features, 1))
        )
        ws = ws_tensor.expand(layer.out_features, 1).cpu().numpy().copy()[:count]
        baked = (
            fake_quantize_weight(weight, bits, layer.per_channel_weights)
            if isinstance(layer, QuantLinear)
            else weight
        )
        q = layer.input_quantizer if isinstance(layer, QuantLinear) else None
        if q is not None and q.enabled and not bool(q.initialized):
            raise ValueError("Uninitialized activation quantizer cannot be faithfully exported")
        abits = q.bits if q is not None else 32
        if abits != 32 and abits > 8:
            raise ValueError("Integer deployment supports activation grids of at most 8 bits")
        signed = q.signed if q is not None else True
        low = -(2 ** (abits - 1) - 1) if signed and abits != 32 else 0
        high = (2 ** (abits - 1) - 1 if signed else 2**abits - 1) if abits != 32 else 0
        layers.append(
            {
                "weight": baked[:count].cpu().numpy().copy(),
                "integer": np.rint(weight[:count].cpu().numpy() / ws).astype(np.int8)
                if bits != 32
                else None,
                "weight_scale": ws.reshape(-1),
                "bias": layer.bias[:count].detach().cpu().numpy().copy(),
                "activation_scale": float(q.scale) if q is not None and q.enabled else 1.0,
                "activation_bits": abits,
                "low": low,
                "high": high,
                "weight_bits": bits,
                "shape": [count, layer.in_features],
            }
        )
    normalizer = policy.normalizer
    manifest = {
        "format_version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "env_config": policy.config.to_dict()["env"],
        "dimensions": policy.dimensions,
        "quant_config": policy.config.to_dict()["quant"],
        "normalizer": jsonable(normalizer.state_dict()),
        "normalizer_settings": {
            "normalized_clip": policy.config.env.normalized_clip,
            "eps": policy.config.env.normalizer_eps,
        },
        "semantics": (
            "normalized float32 input; ReLU hidden layers; tanh(mean); unused log_std head removed"
        ),
        "layers": [
            {
                k: v
                for k, v in layer.items()
                if k not in ("weight", "integer", "weight_scale", "bias")
            }
            for layer in layers
        ],
    }
    return manifest, layers


class FrozenActor(nn.Module):
    """Pre-baked FP32 or actual INT8 operand / INT32 dot-product execution."""

    def __init__(
        self, manifest: dict[str, Any], arrays: dict[str, np.ndarray], integer=False, half=False
    ):
        super().__init__()
        self.specs = manifest["layers"]
        self.integer = integer
        self.use_half = half
        self.count = len(self.specs)
        for i, spec in enumerate(self.specs):
            bias = arrays[f"b{i}"]
            if integer:
                w = arrays[f"q{i}"]
                if spec["activation_bits"] == 32:
                    raise ValueError("Integer execution needs a quantized activation grid")
                self.register_buffer(f"q{i}", torch.from_numpy(w.T.copy()))
                self.register_buffer(f"s{i}", torch.from_numpy(arrays[f"s{i}"]))
                self.register_buffer(f"c{i}", torch.from_numpy(w.astype(np.int32).sum(1)))
            else:
                self.register_buffer(f"w{i}", torch.from_numpy(arrays[f"w{i}"]))
            self.register_buffer(f"b{i}", torch.from_numpy(bias))
        if half:
            self.to(torch.float16)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.to(torch.float16) if self.use_half else inputs
        for i, spec in enumerate(self.specs):
            if spec["activation_bits"] != 32:
                # Float16 variants intentionally use FP16 grid arithmetic: approximate export.
                x = torch.round(x / spec["activation_scale"]).clamp(spec["low"], spec["high"])
                if self.integer:
                    offset = 128 if spec["high"] > 127 else 0
                    dot = torch._int_mm((x - offset).to(torch.int8), getattr(self, f"q{i}"))
                    if offset:
                        dot = dot + offset * getattr(self, f"c{i}")
                    x = dot.float() * (getattr(self, f"s{i}") * spec["activation_scale"])
                    x = x + getattr(self, f"b{i}")
                else:
                    x = x * spec["activation_scale"]
                    x = torch.nn.functional.linear(
                        x, getattr(self, f"w{i}"), getattr(self, f"b{i}")
                    )
            elif self.integer:
                raise ValueError("Full-precision activations cannot be silently quantized")
            else:
                x = torch.nn.functional.linear(x, getattr(self, f"w{i}"), getattr(self, f"b{i}"))
            if i < self.count - 1:
                x = torch.relu(x)
        return torch.tanh(x).float()


def export_bundle(checkpoint: str | Path, destination: Path, mode="float") -> dict[str, Any]:
    manifest, layers = extract_policy(checkpoint)
    arrays = {}
    if mode not in ("float", "integer", "packed4"):
        raise ValueError(mode)
    for i, layer in enumerate(layers):
        arrays[f"b{i}"] = layer["bias"]
        if mode == "float":
            arrays[f"w{i}"] = layer["weight"]
        else:
            if layer["weight_bits"] == 32:
                raise ValueError("Cannot invent integer weights for an FP32 source")
            arrays[f"s{i}"] = layer["weight_scale"]
            if mode == "packed4":
                if layer["weight_bits"] != 4:
                    raise ValueError("Packed INT4 requires a 4-bit source; no re-quantization")
                arrays[f"p{i}"] = pack_nibbles(layer["integer"].astype(np.int16) + 7)
            else:
                arrays[f"q{i}"] = layer["integer"]
    destination.mkdir(parents=True, exist_ok=True)
    np.savez(destination / "weights.npz", **arrays)
    manifest.update(
        {
            "mode": mode,
            "array_bytes": sum(v.nbytes for v in arrays.values()),
            "weights_sha256": file_sha256(destination / "weights.npz"),
        }
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
