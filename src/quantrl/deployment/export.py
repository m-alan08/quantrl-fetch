from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from quantrl.algos.bc import file_sha256
from quantrl.deployment.model import FrozenActor, export_bundle, read_bundle, unpack_nibbles
from quantrl.deployment.onnx_export import export_onnx

BACKENDS = (
    "torch_reference",
    "torch_fp32",
    "torch_fp16",
    "torchscript_fp32",
    "torch_int8",
    "packed4_load_fp32",
    "ort_fp32",
    "ort_fp16",
    "ort_int8",
    "ort_packed4",
    "mlx_fp32",
    "mlx_fp16",
    "mlx_packed4",
    "coreml_fp32",
    "coreml_fp16",
    "coreml_w4",
)


def export_actor(checkpoint: str | Path, destination: Path, backend: str) -> dict:
    if backend not in BACKENDS:
        raise ValueError(backend)
    integer = backend in ("torch_int8", "ort_int8")
    packed = backend in ("packed4_load_fp32", "mlx_packed4", "ort_packed4")
    mode = "integer" if integer else ("packed4" if packed else "float")
    manifest = export_bundle(checkpoint, destination, mode)
    spec, arrays = read_bundle(destination)
    dims = manifest["dimensions"]
    input_dim = dims["observation_dim"] + dims["goal_dim"]
    meta = {
        "backend": backend,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "input_dim": input_dim,
        "source_weight_bits": manifest["quant_config"]["weight_bits"],
        "source_activation_bits": manifest["quant_config"]["activation_bits"],
        "compiled": backend.startswith(("ort_", "coreml_", "mlx_"))
        or backend == "torchscript_fp32",
        "normalization": (
            "Original NumPy float64 statistics, raw clip and normalized clip; float32 output"
        ),
        "weight_storage_bits": 32,
        "activation_operands": "FP32",
        "accumulation": "FP32",
        "arithmetic": "Floating point",
        "dequantization": "None for FP32 source; frozen fake-quant weight values pre-baked for QAT",
        "native_low_precision_claim": "None",
        "logical_array_bytes": manifest["array_bytes"],
    }
    half = backend in ("torch_fp16", "ort_fp16", "mlx_fp16", "coreml_fp16", "coreml_w4")
    if backend.startswith("mlx_"):
        meta["mlx_enable_tf32"] = 0
    if half:
        meta.update(
            weight_storage_bits=16,
            activation_operands="FP16 (boundary FP32)",
            accumulation="Backend dependent; not verified at ISA level",
            arithmetic="FP16 operand graph; runtime may promote operations",
            parity_class="Approximate FP16 export",
        )
    else:
        meta["parity_class"] = (
            "Preserves source grid; floating accumulation can change threshold decisions"
        )
    if integer:
        meta.update(
            weight_storage_bits=8,
            activation_operands="INT8 containers; source low-bit grid preserved",
            accumulation="INT32 dot products; FP32 bias/scale/tanh",
            arithmetic="Integer matrix multiplication, floating point elementwise operations",
            dequantization="INT32 dot product rescaled to FP32 after each linear",
            native_low_precision_claim=("CPU integer primitive; ISA instructions unverified"),
        )
    if packed:
        meta.update(
            weight_storage_bits=4, activation_operands="FP32 with preserved source activation grid"
        )
        if backend == "packed4_load_fp32":
            meta.update(
                dequantization="All weights unpacked once to FP32 at load",
                arithmetic="FP32 matmul; storage-only control",
                native_low_precision_claim="None",
            )
        elif backend == "mlx_packed4":
            meta.update(
                dequantization="Packed uint32 weights consumed by MLX quantized_matmul",
                arithmetic="Mixed packed-weight/float-activation kernel; INT4 ALU not established",
                native_low_precision_claim=("Metal packed-weight kernel; INT4 ALU not established"),
            )
            mlx_arrays: dict[str, Any] = {}
            for i, s in enumerate(spec["layers"]):
                q = unpack_nibbles(arrays[f"p{i}"], tuple(s["shape"]))
                width = ((q.shape[1] + 63) // 64) * 64
                q = np.pad(q, ((0, 0), (0, width - q.shape[1])), constant_values=7).astype(
                    np.uint32
                )
                shifts = np.arange(8, dtype=np.uint32) * 4
                packed_w = (q.reshape(q.shape[0], -1, 8) << shifts).sum(-1, dtype=np.uint32)
                scales = np.repeat(arrays[f"s{i}"][:, None], width // 64, axis=1)
                mlx_arrays.update(
                    {
                        f"q{i}": packed_w,
                        f"s{i}": scales,
                        f"z{i}": -7 * scales,
                        f"b{i}": arrays[f"b{i}"],
                    }
                )
            np.savez(destination / "mlx_weights.npz", **mlx_arrays)
            meta["logical_array_bytes"] = sum(v.nbytes for v in mlx_arrays.values())
    if backend.startswith("ort_"):
        export_onnx(
            destination,
            destination / "actor.onnx",
            integer=integer,
            half=half,
            packed4=backend == "ort_packed4",
        )
        import onnx

        meta["logical_array_bytes"] = sum(
            len(t.raw_data) for t in onnx.load(destination / "actor.onnx").graph.initializer
        )
        if backend == "ort_packed4":
            meta.update(
                dequantization="ORT MatMulNBits consumes packed blocks; accuracy_level=0",
                arithmetic="Packed W4 / FP32 activation operator; INT4 ALU not established",
                native_low_precision_claim="Verified CPU packed-weight kernel, no ISA claim",
            )
    if backend == "torchscript_fp32" or backend.startswith("coreml_"):
        module = FrozenActor(spec, arrays).eval()
        traced = torch.jit.trace(module, torch.zeros(1, input_dim), check_trace=True)
        if backend == "torchscript_fp32":
            torch.jit.freeze(traced).save(str(destination / "actor.ts"))
        else:
            import coremltools as ct

            if backend == "coreml_w4" and manifest["quant_config"]["weight_bits"] != 32:
                raise ValueError(
                    "Core ML weight compressor uses a different grid; only "
                    "explicit new PTQ of FP32 sources is supported"
                )
            model = ct.convert(
                traced,
                inputs=[ct.TensorType(name="inputs", shape=(1, input_dim))],
                outputs=[ct.TensorType(name="actions")],
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.macOS15,
                compute_precision=ct.precision.FLOAT16 if half else ct.precision.FLOAT32,
                compute_units=ct.ComputeUnit.CPU_ONLY,
            )
            if backend == "coreml_w4":
                from coremltools.optimize.coreml import (
                    OpLinearQuantizerConfig,
                    OptimizationConfig,
                    linear_quantize_weights,
                )

                model = linear_quantize_weights(
                    model,
                    OptimizationConfig(
                        global_config=OpLinearQuantizerConfig(
                            mode="linear_symmetric",
                            dtype="int4",
                            granularity="per_channel",
                            weight_threshold=0,
                        )
                    ),
                )
                meta.update(
                    weight_storage_bits=4,
                    arithmetic="Core ML floating-point computation with compressed weights",
                    dequantization="Core ML constexpr weight decompression; not integer arithmetic",
                    parity_class="Explicit new Core ML weight-only PTQ; does not preserve QAT grid",
                    native_low_precision_claim=(
                        "None; compression does not establish integer execution"
                    ),
                )
            model.save(str(destination / "actor.mlpackage"))
            meta["compute_units"] = "CPU_ONLY; no claim about Neural Engine placement"
    if backend in (
        "ort_fp32",
        "ort_fp16",
        "ort_int8",
        "ort_packed4",
        "torchscript_fp32",
        "mlx_packed4",
    ) or backend.startswith("coreml_"):
        (destination / "weights.npz").unlink()
    if half and backend in ("torch_fp16", "mlx_fp16"):
        # Persist actual half parameters, not FP32 copies that merely cast on loading.
        half_arrays: dict[str, Any] = {k: v.astype(np.float16) for k, v in arrays.items()}
        np.savez(destination / "weights.npz", **half_arrays)
        manifest["weights_sha256"] = file_sha256(destination / "weights.npz")
        manifest["array_bytes"] = sum(v.size * 2 for v in arrays.values())
        meta["logical_array_bytes"] = manifest["array_bytes"]
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = [p for p in destination.rglob("*") if p.is_file() and p.name != "deployment.json"]
    meta["source_checkpoint_bytes"] = Path(checkpoint).stat().st_size
    meta["serialized_bytes"] = sum(p.stat().st_size for p in files)
    if backend == "torch_reference":
        meta["serialized_bytes"] = Path(checkpoint).stat().st_size
        meta["artifact_note"] = (
            "Research reference loads full training state; use slim torch_fp32 baseline"
        )
    meta["files"] = {str(p.relative_to(destination)): file_sha256(p) for p in files}
    (destination / "deployment.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
