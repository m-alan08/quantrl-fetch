from __future__ import annotations

import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

from quantrl.algos.bc import file_sha256
from quantrl.algos.sac import SACAgent
from quantrl.checkpoint import deterministic_policy_function, load_policy, save_checkpoint
from quantrl.config import QuantConfig, RunConfig, SACConfig
from quantrl.deployment.export import export_actor
from quantrl.deployment.model import pack_nibbles, unpack_nibbles
from quantrl.deployment.runtime import DeployedPolicy
from quantrl.envs.factory import EnvDimensions
from quantrl.envs.normalizer import GoalObservationNormalizer
from quantrl.quant.layers import actor_linear_factory


@pytest.fixture(params=[32, 4, 8])
def source(request, tmp_path):
    bits = request.param
    torch.set_num_threads(1)
    torch.manual_seed(421)
    config = RunConfig(
        device="cpu",
        sac=SACConfig(hidden_sizes=[32, 32]),
        quant=QuantConfig(
            method="fp32" if bits == 32 else "qat_scratch",
            weight_bits=bits,
            activation_bits=bits,
            per_channel_weights=True,
        ),
    )
    agent = SACAgent(13, 4, config.sac, actor_linear_factory=actor_linear_factory(config.quant))
    x = torch.randn(128, 13) * 2
    agent.actor(x)
    normalizer = GoalObservationNormalizer(10, 3)
    normalizer.update(
        np.random.default_rng(0).normal(size=(128, 10)),
        np.random.default_rng(1).normal(size=(128, 3)),
    )
    path = tmp_path / "source.pt"
    save_checkpoint(
        path, config, agent.state_dict(), normalizer, asdict(EnvDimensions(10, 3, 4, 50)), {}, 0
    )
    return path, bits


def test_nibble_packing_preserves_odd_shapes_and_all_levels():
    original = np.arange(35, dtype=np.int16).reshape(5, 7) % 16
    packed = pack_nibbles(original)
    assert packed.nbytes == 18
    np.testing.assert_array_equal(unpack_nibbles(packed, original.shape), original)
    for values in [np.array([-1]), np.array([16]), np.array([0.5])]:
        with pytest.raises(ValueError):
            pack_nibbles(values)


@pytest.mark.parametrize(
    "backend",
    [
        "torch_fp32",
        "torchscript_fp32",
        "torch_int8",
        "packed4_load_fp32",
        "ort_fp32",
        "ort_int8",
        "ort_packed4",
    ],
)
def test_export_parity_normalization_and_source_preservation(source, tmp_path, backend):
    path, bits = source
    if "int8" in backend and bits == 32:
        pytest.skip("No implicit FP32 quantization")
    if backend in ("packed4_load_fp32", "ort_packed4") and bits != 4:
        pytest.skip("Packed nibble export requires 4-bit grid")
    if backend.startswith("ort"):
        pytest.importorskip("onnxruntime")
        pytest.importorskip("onnx")
    digest = file_sha256(path)
    destination = tmp_path / backend
    meta = export_actor(path, destination, backend)
    deployed = DeployedPolicy(destination)
    policy = load_policy(path)
    rng = np.random.default_rng(51)
    x = rng.normal(size=(100, 13)).astype(np.float32) * 3
    x[:2] = np.array([100, -100])[:, None]
    reference = deterministic_policy_function(policy.actor)(x)
    np.testing.assert_allclose(deployed(x), reference, atol=2e-5, rtol=1e-5)
    obs = rng.normal(size=(8, 10))
    goals = rng.normal(size=(8, 3))
    np.testing.assert_array_equal(deployed.normalizer(obs, goals), policy.normalizer(obs, goals))
    assert deployed(x[:1]).shape == (1, 4)
    assert np.max(np.abs(deployed(x))) <= 1
    assert file_sha256(path) == digest
    assert meta["checkpoint_sha256"] == digest
    if "int8" in backend:
        assert meta["accumulation"].startswith("INT32")
    with pytest.raises(ValueError):
        deployed(np.full((1, 13), np.nan, np.float32))
    with pytest.raises(ValueError):
        deployed(np.zeros((1, 12), np.float32))


def test_refuse_different_quantization_and_check_serialization(source, tmp_path):
    path, bits = source
    if bits == 32:
        with pytest.raises(ValueError, match="invent"):
            export_actor(path, tmp_path / "bad", "torch_int8")
    if bits != 4:
        with pytest.raises(ValueError):
            export_actor(path, tmp_path / "pack", "packed4_load_fp32")
    destination = tmp_path / "fp32"
    export_actor(path, destination, "torch_fp32")
    with (destination / "weights.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        DeployedPolicy(destination)


@pytest.mark.skipif(
    os.environ.get("QUANTRL_DEPLOYMENT_METAL_TESTS") != "1", reason="Explicit Metal runtime test"
)
def test_mlx_export_preserves_grid(source, tmp_path):
    pytest.importorskip("mlx.core")
    path, bits = source
    for backend in ["mlx_fp32"] + (["mlx_packed4"] if bits == 4 else []):
        export_actor(path, tmp_path / backend, backend)
        runtime = DeployedPolicy(tmp_path / backend)
        x = np.random.default_rng(3).normal(size=(16, 13)).astype(np.float32)
        expected = deterministic_policy_function(load_policy(path).actor)(x)
        np.testing.assert_allclose(runtime(x), expected, atol=2e-5, rtol=1e-5)


def test_profiler_creates_missing_output_parent(source, tmp_path):
    import json
    import subprocess
    import sys

    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    path, bits = source
    backend = "ort_fp32" if bits == 32 else "ort_int8"
    artifact = tmp_path / "actor"
    export_actor(path, artifact, backend)
    inputs = tmp_path / "inputs.npz"
    np.savez(
        inputs,
        inputs=np.zeros((64, 13), np.float32),
        observations=np.zeros((64, 10)),
        goals=np.zeros((64, 3)),
    )
    output = tmp_path / "previously_missing" / "nested" / "profile.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/deployment_worker.py",
            "--artifact",
            str(artifact),
            "--inputs",
            str(inputs),
            "--output",
            str(output),
            "--stage",
            "profile",
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    evidence = json.loads(output.read_text())
    assert evidence["kernel_events"]
    assert all(e["provider"] == "CPUExecutionProvider" for e in evidence["kernel_events"])
    if bits != 32:
        assert any(e["op_name"] == "MatMulInteger" for e in evidence["kernel_events"])
