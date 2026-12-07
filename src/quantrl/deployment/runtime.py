from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from quantrl.deployment.artifacts import read_bundle, restore_normalizer, unpack_nibbles


class DeployedPolicy:
    """Synchronous NumPy host boundary, including device transfer for GPU runtimes."""

    def __init__(self, artifact: str | Path):
        self.path = Path(artifact)
        self.manifest = json.loads((self.path / "deployment.json").read_text())
        self.backend = self.manifest["backend"]
        self.loaded_array_bytes = 0
        self.mx: Any = None
        self.module: Any = None
        self.torch: Any = None
        if self.backend.startswith("torch") or self.backend == "packed4_load_fp32":
            import torch

            self.torch = torch
            torch.set_num_threads(1)
        if self.backend == "torch_reference":
            from quantrl.checkpoint import deterministic_policy_function, load_policy

            policy = load_policy(self.manifest["checkpoint"])
            self.normalizer = policy.normalizer
            self.module = policy.actor
            self.reference = deterministic_policy_function(policy.actor)
            self.loaded_array_bytes = sum(
                t.numel() * t.element_size() for t in policy.actor.state_dict().values()
            )
            return
        if self.backend.startswith(("ort_", "coreml_")) or self.backend in (
            "torchscript_fp32",
            "mlx_packed4",
        ):
            spec = json.loads((self.path / "manifest.json").read_text())
            arrays: dict[str, np.ndarray] = {}
        else:
            spec, arrays = read_bundle(self.path)
        self.spec = spec
        self.normalizer = restore_normalizer(spec)
        self.loaded_array_bytes = self.manifest["logical_array_bytes"]
        if self.backend in (
            "torch_fp32",
            "torch_fp16",
            "torch_int8",
            "packed4_load_fp32",
            "torchscript_fp32",
        ):
            if self.backend == "packed4_load_fp32":
                converted = {}
                for i, s in enumerate(spec["layers"]):
                    q = unpack_nibbles(arrays[f"p{i}"], tuple(s["shape"])).astype(np.int16) - 7
                    converted[f"w{i}"] = q.astype(np.float32) * arrays[f"s{i}"][:, None]
                    converted[f"b{i}"] = arrays[f"b{i}"]
                arrays = converted
                self.loaded_array_bytes = self.manifest["logical_array_bytes"]
            if self.backend == "torchscript_fp32":
                self.module = torch.jit.load(str(self.path / "actor.ts")).eval()
            else:
                from quantrl.deployment.model import FrozenActor

                self.module = FrozenActor(
                    spec,
                    arrays,
                    integer=self.backend == "torch_int8",
                    half=self.backend == "torch_fp16",
                ).eval()
        elif self.backend.startswith("ort_"):
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.session = ort.InferenceSession(
                str(self.path / "actor.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        elif self.backend.startswith("coreml_"):
            import coremltools as ct

            self.module = ct.models.MLModel(
                str(self.path / "actor.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY
            )
        elif self.backend.startswith("mlx_"):
            import mlx.core as mx

            mx.config.update("MLX_ENABLE_TF32", 0)
            self.mx = mx
            mx.set_default_device(mx.gpu)
            dtype = mx.float16 if self.backend == "mlx_fp16" else mx.float32
            self.mlx_weights = []
            if self.backend == "mlx_packed4":
                # Exported uint32 values use MLX's affine packing, not a different quantizer.
                with np.load(self.path / "mlx_weights.npz", allow_pickle=False) as data:
                    packed = {k: data[k].copy() for k in data.files}
                self.loaded_array_bytes = sum(v.nbytes for v in packed.values())
                for i, _spec_layer in enumerate(spec["layers"]):
                    self.mlx_weights.append(
                        tuple(mx.array(packed[f"{key}{i}"]) for key in ("q", "s", "z", "b"))
                    )
            else:
                self.loaded_array_bytes = sum(
                    v.size * (2 if self.backend == "mlx_fp16" else 4) for v in arrays.values()
                )
                self.mlx_weights = [
                    (mx.array(arrays[f"w{i}"], dtype=dtype), mx.array(arrays[f"b{i}"], dtype=dtype))
                    for i in range(len(spec["layers"]))
                ]
            mx.eval(self.mlx_weights)
        else:
            raise ValueError(f"Unknown backend {self.backend}")

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.manifest["input_dim"] or not np.isfinite(x).all():
            raise ValueError("Expected finite (batch,input_dim) inputs")
        if self.backend == "torch_reference":
            result = self.reference(x)
        elif self.backend.startswith("torch") or self.backend == "packed4_load_fp32":
            with self.torch.inference_mode():
                result = self.module(self.torch.from_numpy(x)).float().numpy()
        elif self.backend.startswith("ort_"):
            result = self.session.run(["actions"], {"inputs": x})[0]
        elif self.backend.startswith("coreml_"):
            if x.shape[0] != 1:
                raise ValueError("Core ML export has fixed batch size 1")
            result = self.module.predict({"inputs": x})["actions"]
        else:
            mx = self.mx
            a = mx.array(x, dtype=mx.float16 if self.backend == "mlx_fp16" else mx.float32)
            for i, (layer, spec) in enumerate(
                zip(self.mlx_weights, self.spec["layers"], strict=True)
            ):
                if spec["activation_bits"] != 32:
                    a = (
                        mx.clip(mx.round(a / spec["activation_scale"]), spec["low"], spec["high"])
                        * spec["activation_scale"]
                    )
                if self.backend == "mlx_packed4":
                    width = layer[0].shape[1] * 8
                    if width > a.shape[1]:
                        a = mx.pad(a, [(0, 0), (0, width - a.shape[1])])
                    a = (
                        mx.quantized_matmul(
                            a, layer[0], layer[1], layer[2], transpose=True, group_size=64, bits=4
                        )
                        + layer[3]
                    )
                else:
                    a = a @ layer[0].T + layer[1]
                if i < len(self.spec["layers"]) - 1:
                    a = mx.maximum(a, 0)
            a = mx.tanh(a).astype(mx.float32)
            mx.eval(a)
            result = np.array(a)
        return np.asarray(result, dtype=np.float32)

    def policy(self, observations: np.ndarray, goals: np.ndarray) -> np.ndarray:
        return self(self.normalizer(observations, goals))
