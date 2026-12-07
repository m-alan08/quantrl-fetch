#!/usr/bin/env python3
"""Fresh-process deployment timings or closed-loop evaluation; no training."""

from __future__ import annotations

# ruff: noqa: E402 -- Startup timer must precede optional runtime imports.
import time

PROCESS_START = time.perf_counter_ns()

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import psutil

from quantrl.deployment.runtime import DeployedPolicy


def stats(times):
    values = np.asarray(times, dtype=np.float64)
    return {
        "median_us": float(np.median(values) / 1000),
        "p95_us": float(np.percentile(values, 95) / 1000),
        "p99_us": float(np.percentile(values, 99) / 1000),
        "mean_us": float(values.mean() / 1000),
    }


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--stage", choices=["bench", "development", "heldout", "profile"], default="bench"
    )
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--rep", type=int, default=0)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.iterations < 1 or args.warmup < 1:
        raise ValueError("Positive benchmark budgets required")
    process = psutil.Process()
    before = process.memory_info().rss
    start = time.perf_counter_ns()
    actor = DeployedPolicy(args.artifact)
    load_ns = time.perf_counter_ns() - start
    input_file = np.load(args.inputs, allow_pickle=False)
    inputs = input_file["inputs"]
    obs = input_file["observations"]
    goals = input_file["goals"]
    start = time.perf_counter_ns()
    actor(inputs[:1])
    first_ns = time.perf_counter_ns() - start
    startup_ns = time.perf_counter_ns() - PROCESS_START
    result = {
        "artifact": args.artifact,
        "backend": actor.backend,
        "rep": args.rep,
        "stage": args.stage,
        "runtime_load_ms": load_ns / 1e6,
        "first_action_ms": first_ns / 1e6,
        "process_start_to_first_action_ms": startup_ns / 1e6,
        "rss_before_load_bytes": before,
        "rss_after_first_action_bytes": process.memory_info().rss,
        "rss_delta_bytes": process.memory_info().rss - before,
        "loaded_array_bytes": actor.loaded_array_bytes,
        "timestamp_unix": time.time(),
    }
    if args.stage == "bench":
        batches = [1] if actor.backend.startswith("coreml_") else [1, 8, 64]
        result["batches"] = []
        for batch in batches:
            x = inputs[:batch]
            for _ in range(args.warmup):
                actor(x)
            durations = []
            for i in range(args.iterations):
                # Change input windows to avoid benchmarking a constant-result cache.
                index = i % (len(inputs) - batch + 1)
                x = inputs[index : index + batch]
                start = time.perf_counter_ns()
                actor(x)
                durations.append(time.perf_counter_ns() - start)
            result["batches"].append(
                {
                    "batch_size": batch,
                    **stats(durations),
                    "throughput_actions_per_second": batch * 1e9 / float(np.mean(durations)),
                    "durations_ns": durations,
                }
            )
        e2e = []
        for i in range(args.iterations):
            j = i % len(obs)
            start = time.perf_counter_ns()
            actor.policy(obs[j : j + 1], goals[j : j + 1])
            e2e.append(time.perf_counter_ns() - start)
        result["preprocess_and_inference"] = {**stats(e2e), "durations_ns": e2e}
        if actor.mx is not None:
            result["mlx_active_memory_bytes"] = actor.mx.get_active_memory()
            result["mlx_peak_memory_bytes"] = actor.mx.get_peak_memory()
    elif args.stage in ("development", "heldout"):
        from quantrl.checkpoint import deterministic_policy_function, load_policy
        from quantrl.config import EnvConfig
        from quantrl.envs.factory import make_env

        reference_policy = load_policy(actor.manifest["checkpoint"])
        reference = deterministic_policy_function(reference_policy.actor)
        spec = json.loads((Path(args.artifact) / "manifest.json").read_text())
        env = make_env(EnvConfig(**spec["env_config"]))
        seeds = (
            list(range(11000000, 11000020))
            if args.stage == "development"
            else list(range(12000000, 12000100))
        )
        outcomes = []
        inference = []
        simulation = []
        errors = []
        start_eval = time.perf_counter()
        try:
            for seed in seeds:
                observation, _ = env.reset(seed=seed)
                done = False
                ret = 0.0
                info: dict = {}
                while not done:
                    x = actor.normalizer(observation["observation"], observation["desired_goal"])[
                        None
                    ]
                    start = time.perf_counter_ns()
                    action = actor(x)[0]
                    inference.append(time.perf_counter_ns() - start)
                    expected = reference(x)[0]
                    errors.append(float(np.mean(np.square(action - expected))))
                    if not np.isfinite(action).all() or np.any(np.abs(action) > 1.000001):
                        raise ValueError("Invalid deployed action")
                    start = time.perf_counter_ns()
                    observation, reward, terminated, truncated, info = env.step(action)
                    simulation.append(time.perf_counter_ns() - start)
                    ret += float(reward)
                    done = terminated or truncated
                distance = float(
                    np.linalg.norm(observation["achieved_goal"] - observation["desired_goal"])
                )
                outcomes.append(
                    {
                        "seed": seed,
                        "success": float(info["is_success"]),
                        "return": ret,
                        "final_distance": distance,
                    }
                )
        finally:
            env.close()
        result.update(
            {
                "episodes": len(outcomes),
                "success_rate": float(np.mean([o["success"] for o in outcomes])),
                "mean_return": float(np.mean([o["return"] for o in outcomes])),
                "mean_final_distance": float(np.mean([o["final_distance"] for o in outcomes])),
                "source_action_mse_on_deployed_trajectory": float(np.mean(errors)),
                "inference": stats(inference),
                "simulation_step": stats(simulation),
                "wall_seconds": time.perf_counter() - start_eval,
                "outcomes": outcomes,
            }
        )
    elif actor.backend.startswith("ort_"):
        import onnx
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(args.output).with_suffix(""))
        optimized = Path(args.artifact) / "profile_optimized.onnx"
        options.optimized_model_filepath = str(optimized)
        session = ort.InferenceSession(
            str(Path(args.artifact) / "actor.onnx"), options, providers=["CPUExecutionProvider"]
        )
        session.run(None, {"inputs": inputs[:1]})
        profile = session.end_profiling()
        events = json.loads(Path(profile).read_text())
        result["kernel_events"] = [
            {
                "name": e["name"],
                "provider": e.get("args", {}).get("provider"),
                "op_name": e.get("args", {}).get("op_name"),
            }
            for e in events
            if e.get("cat") == "Node"
        ]
        model = onnx.load(optimized)
        result["optimized_ops"] = [n.op_type for n in model.graph.node]
        result["initializer_bytes"] = sum(len(t.raw_data) for t in model.graph.initializer)
        result["initializer_types"] = [
            onnx.TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer
        ]
    elif actor.backend == "torch_int8":
        import torch

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            actor(inputs[:1])
        result["kernel_events"] = [e.key for e in prof.key_averages()]
        assert "aten::_int_mm" in result["kernel_events"]
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result["peak_rss_bytes"] = (
        usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024
    )
    result["rss_at_end_bytes"] = process.memory_info().rss
    write(args.output, result)


if __name__ == "__main__":
    main()
