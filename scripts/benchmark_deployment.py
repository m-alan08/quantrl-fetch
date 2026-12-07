#!/usr/bin/env python3
"""Export, validate, and benchmark immutable policies in isolated sequential workers."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from quantrl.algos.bc import file_sha256
from quantrl.checkpoint import deterministic_policy_function, load_policy
from quantrl.deployment.export import export_actor
from quantrl.deployment.runtime import DeployedPolicy
from quantrl.distillation_experiment import atomic_json
from quantrl.quant.layers import QuantLinear
from quantrl.utils.run_info import collect_run_metadata


def validate_plan(plan):
    if set(plan) != {"artifact_dir", "results_dir", "warmup", "iterations", "repetitions", "cases"}:
        raise ValueError("Unexpected deployment plan fields")
    for key in ("warmup", "iterations", "repetitions"):
        if type(plan[key]) is not int or plan[key] <= 0:
            raise ValueError(f"{key} must be positive integer")
    names = []
    for case in plan["cases"]:
        if set(case) != {"name", "task", "checkpoint", "backends"}:
            raise ValueError("Invalid case keys")
        if case["task"] not in ("reach", "push") or not case["backends"]:
            raise ValueError("Invalid task/backends")
        if len(set(case["backends"])) != len(case["backends"]):
            raise ValueError("Duplicate backends")
        names.append(case["name"])
    if not names or len(set(names)) != len(names):
        raise ValueError("Duplicate or empty cases")


def prepare(plan, root):
    torch.set_num_threads(1)
    exports = []
    failures = []
    for case in plan["cases"]:
        source = load_policy(case["checkpoint"])
        reference = deterministic_policy_function(source.actor)
        data = torch.load(
            f"runs/distillation_v1/{case['task']}_seed0/validation.pt", weights_only=False
        )
        x = source.normalizer(data["raw_observations"], data["raw_goals"])
        inputs_path = Path(plan["artifact_dir"]) / case["name"] / "inputs.npz"
        inputs_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            inputs_path, inputs=x, observations=data["raw_observations"], goals=data["raw_goals"]
        )
        rng = np.random.default_rng(710)
        random_inputs = rng.uniform(-5, 5, (128, x.shape[1])).astype(np.float32)
        boundary = np.zeros((64, x.shape[1]), np.float32)
        first = next(iter(source.actor.network))
        if isinstance(first, QuantLinear) and first.input_quantizer.enabled:
            scale = float(first.input_quantizer.scale)
            offsets = np.tile(np.array([-1e-6, 0, 1e-6, 0], np.float32), 16)
            boundary[:, 0] = (np.arange(64) % 8 - 4 + 0.5 + offsets) * scale
        tests = {"representative": x, "random": random_inputs, "boundaries": boundary}
        for backend in case["backends"]:
            directory = Path(plan["artifact_dir"]) / case["name"] / backend
            try:
                start = time.perf_counter()
                meta = export_actor(case["checkpoint"], directory, backend)
                actor = DeployedPolicy(directory)
                parity = {}
                for kind, values in tests.items():
                    expected = reference(values)
                    actual = (
                        np.concatenate([actor(v[None]) for v in values])
                        if backend.startswith("coreml_")
                        else actor(values)
                    )
                    if not np.isfinite(actual).all() or np.any(np.abs(actual) > 1.000001):
                        raise ValueError("Invalid output")
                    error = actual - expected
                    parity[kind] = {
                        "max_abs_error": float(np.max(np.abs(error))),
                        "action_mse": float(np.mean(error**2)),
                        "p99_abs_error": float(np.percentile(np.abs(error), 99)),
                        "fraction_actions_above_1e4": float(
                            np.mean(np.max(np.abs(error), axis=1) > 1e-4)
                        ),
                    }
                exports.append(
                    {
                        **meta,
                        "case": case["name"],
                        "task": case["task"],
                        "artifact": str(directory),
                        "inputs": str(inputs_path),
                        "parity": parity,
                        "export_and_parity_wall_seconds": time.perf_counter() - start,
                        "parity_threshold_pass": parity["representative"]["max_abs_error"] <= 1e-4,
                    }
                )
                print(
                    "exported",
                    case["name"],
                    backend,
                    "error",
                    parity["representative"]["max_abs_error"],
                    flush=True,
                )
            except Exception:
                failures.append(
                    {
                        "case": case["name"],
                        "backend": backend,
                        "stage": "export_or_parity",
                        "traceback": traceback.format_exc(),
                    }
                )
                print("FAILED", case["name"], backend, flush=True)
            atomic_json(root / "exports.json", exports)
            atomic_json(root / "failures.json", failures)
    return exports


def worker(item, root, stage, rep, plan):
    path = root / "workers" / stage / f"{item['case']}__{item['backend']}__{rep}.json"
    if path.exists():
        return
    args = [
        sys.executable,
        "scripts/deployment_worker.py",
        "--artifact",
        item["artifact"],
        "--inputs",
        item["inputs"],
        "--output",
        str(path),
        "--stage",
        stage,
        "--rep",
        str(rep),
        "--iterations",
        str(plan["iterations"]),
        "--warmup",
        str(plan["warmup"]),
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "MLX_ENABLE_TF32": "0",
    }
    start = time.perf_counter()
    result = subprocess.run(args, capture_output=True, text=True, env=env, timeout=600)
    if result.returncode:
        failures = json.loads((root / "failures.json").read_text())
        failures.append(
            {
                "case": item["case"],
                "backend": item["backend"],
                "stage": stage,
                "rep": rep,
                "returncode": result.returncode,
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-10000:],
            }
        )
        atomic_json(root / "failures.json", failures)
    else:
        payload = json.loads(path.read_text())
        payload["parent_process_launch_to_exit_ms"] = (time.perf_counter() - start) * 1000
        atomic_json(path, payload)
        failures = json.loads((root / "failures.json").read_text())
        for failure in failures:
            if (
                failure.get("case"),
                failure.get("backend"),
                failure.get("stage"),
                failure.get("rep"),
            ) == (item["case"], item["backend"], stage, rep):
                failure["resolved_by"] = str(path)
        atomic_json(root / "failures.json", failures)
    print(stage, rep, item["case"], item["backend"], result.returncode, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/deployment/m5.json")
    parser.add_argument(
        "--stage",
        choices=["prepare", "bench", "development", "heldout", "profile", "all"],
        default="all",
    )
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    validate_plan(plan)
    root = Path(plan["results_dir"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists() and json.loads((root / "plan.json").read_text()) != plan:
        raise ValueError("Changed plan; use new directories")
    atomic_json(root / "plan.json", plan)
    if args.stage in ("prepare", "all"):
        if (root / "heldout_manifest.json").exists():
            raise ValueError("Held-out artifacts are frozen; preparation is prohibited")
        exports = prepare(plan, root)
        versions = {
            name: metadata.version(name)
            for name in ["torch", "numpy", "onnx", "onnxruntime", "coremltools", "mlx", "psutil"]
        }
        hardware = (
            subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if sys.platform == "darwin"
            else platform.processor()
        )
        atomic_json(
            root / "metadata.json",
            {
                **collect_run_metadata(0),
                "hardware": hardware,
                "versions": versions,
                "memory_bytes": __import__("psutil").virtual_memory().total,
                "cpu_threads": 1,
                "thermal_control": "Randomized repeated order; clocks/thermal state not controlled",
                "power": "Not measured",
                "mlx_enable_tf32": 0,
            },
        )
    else:
        exports = json.loads((root / "exports.json").read_text())
    for item in exports:
        if file_sha256(item["checkpoint"]) != item["checkpoint_sha256"]:
            raise ValueError(f"Source checkpoint changed: {item['checkpoint']}")
    for stage in ["bench", "development", "profile", "heldout"]:
        if args.stage not in (stage, "all"):
            continue
        if stage == "heldout":
            manifest = [
                {
                    "artifact": e["artifact"],
                    "files": e["files"],
                    "checkpoint_sha256": e["checkpoint_sha256"],
                }
                for e in exports
            ]
            path = root / "heldout_manifest.json"
            if path.exists() and json.loads(path.read_text()) != manifest:
                raise ValueError("Held-out manifest mismatch")
            for item in manifest:
                for name, digest in item["files"].items():
                    if file_sha256(Path(item["artifact"]) / name) != digest:
                        raise ValueError("Artifact changed before holdout")
            atomic_json(path, manifest)
        repetitions = plan["repetitions"] if stage == "bench" else 1
        for rep in range(repetitions):
            order = list(exports)
            random.Random(213 + rep).shuffle(order)
            atomic_json(
                root / f"{stage}_order_{rep}.json", [f"{e['case']}/{e['backend']}" for e in order]
            )
            for item in order:
                if stage == "profile" and item["backend"] not in [
                    "torch_int8",
                    "ort_int8",
                    "ort_packed4",
                    "ort_fp32",
                    "ort_fp16",
                ]:
                    continue
                worker(item, root, stage, rep, plan)


if __name__ == "__main__":
    main()
