#!/usr/bin/env python3
"""Freeze checkpoint hashes and evaluate fixed final policies once on held-out seeds."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from quantrl.algos.bc import agreement_loss, file_sha256
from quantrl.checkpoint import deterministic_policy_function, load_policy
from quantrl.distillation_experiment import atomic_json
from quantrl.envs.factory import make_env
from quantrl.eval.evaluate import evaluate_policy
from quantrl.utils.run_info import collect_run_metadata

PRIMARY_METHODS = {
    "fp32",
    "ptq",
    "qat_adaptive",
    "kd",
    "kd_rl",
    "qat_scratch_historical",
    "qat_finetune_historical",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", default="results/distillation_v1")
    args = parser.parse_args()
    development = Path(args.development)
    plan = json.loads((development / "plan.json").read_text())
    source = [
        r
        for r in json.loads((development / "results.json").read_text())
        if r["method"] in PRIMARY_METHODS
    ]
    expected = len(plan["seeds"]) * (
        len(plan["tasks"]) + 6 * sum(len(b) for b in plan["tasks"].values())
    )
    if len(source) != expected:
        raise ValueError(f"Incomplete development comparison: {len(source)} of {expected} policies")
    heldout = development / "heldout"
    heldout.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "policies": [
            {k: r[k] for k in ("task", "seed", "bits", "method", "checkpoint", "checkpoint_sha256")}
            for r in source
        ],
        "episode_seeds": list(range(plan["heldout_offset"], plan["heldout_offset"] + 100)),
        "rule": "All fixed final policies; no checkpoint or hyperparameter selection",
    }
    path = heldout / "frozen_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Held-out manifest is frozen; policies or seeds changed")
    for policy in manifest["policies"]:
        if file_sha256(policy["checkpoint"]) != policy["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {policy['checkpoint']}")
    atomic_json(path, manifest)
    result_path = heldout / "results.json"
    rows = json.loads(result_path.read_text()) if result_path.exists() else []
    done = {(r["task"], r["seed"], r["bits"], r["method"]) for r in rows}
    atomic_json(heldout / "metadata.json", collect_run_metadata(0))
    atomic_json(
        heldout / "plan.json", {**plan, "eval_episodes": 100, "evaluation_split": "heldout"}
    )
    torch.set_num_threads(1)
    start = time.perf_counter()
    for row in source:
        key = (row["task"], row["seed"], row["bits"], row["method"])
        if key in done:
            continue
        policy = load_policy(row["checkpoint"])
        env = make_env(policy.config.env)
        try:
            result, outcomes = evaluate_policy(
                env,
                deterministic_policy_function(policy.actor),
                policy.normalizer,
                manifest["episode_seeds"],
                bootstrap_resamples=10000,
            )
        finally:
            env.close()
        validation = torch.load(
            Path(plan["output_dir"]) / f"{row['task']}_seed{row['seed']}" / "validation.pt",
            weights_only=False,
        )
        x = policy.normalizer(validation["raw_observations"], validation["raw_goals"])
        with torch.no_grad():
            mse, kl = agreement_loss(
                policy.actor,
                torch.as_tensor(x),
                torch.as_tensor(validation["means"]),
                torch.as_tensor(validation["log_stds"]),
            )
        rows.append(
            {
                **row,
                **result.to_dict(),
                "outcomes": [asdict(o) for o in outcomes],
                "evaluation_split": "heldout",
                "validation_action_mse": mse.item(),
                "validation_gaussian_kl": kl.item(),
                "agreement_inputs": "policy_normalizer(raw_observations, raw_goals)",
            }
        )
        atomic_json(result_path, rows)
        print(f"{key}: success={result.success_rate:.3f} ({len(rows)}/{len(source)})", flush=True)
    atomic_json(
        heldout / "evaluation_cost.json",
        {
            "wall_seconds": time.perf_counter() - start,
            "episodes": len(source) * 100,
            "environment_steps": len(source) * 100 * 50,
        },
    )
    atomic_json(
        heldout / "resources.json", json.loads((development / "resources.json").read_text())
    )


if __name__ == "__main__":
    main()
