#!/usr/bin/env python3
"""Audit and evaluate corrected-grid historical QAT actors; keep primary policies fixed."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from quantrl.algos.bc import agreement_loss, file_sha256
from quantrl.checkpoint import deterministic_policy_function, load_checkpoint, load_policy
from quantrl.distillation_experiment import atomic_json
from quantrl.envs.factory import make_env
from quantrl.eval.evaluate import evaluate_policy


def main():
    torch.set_num_threads(1)
    root = Path("results/distillation_v1")
    heldout = root / "heldout"
    plan = json.loads((root / "plan.json").read_text())
    inventory: list[dict[str, Any]] = []
    for path in sorted(Path("runs/v2").glob("*/checkpoint.pt")):
        policy = load_policy(path)
        inventory.append(
            {
                "path": str(path),
                "sha256": file_sha256(path),
                "config": policy.config.to_dict(),
                "dimensions": policy.dimensions,
            }
        )
    audit_path = root / "v2_checkpoint_audit.json"
    if audit_path.exists() and json.loads(audit_path.read_text()) != inventory:
        raise ValueError("Corrected research checkpoints changed")
    atomic_json(audit_path, inventory)
    policies: list[dict[str, Any]] = []
    for task, widths in plan["tasks"].items():
        for seed in plan["seeds"]:
            for bits in widths:
                for method in ("qat_scratch", "qat_finetune"):
                    path = (
                        Path("runs/v2")
                        / f"fetch_{task}_fp32_{method}_w{bits}a{bits}_seed{seed}/checkpoint.pt"
                    )
                    policy = load_policy(path)
                    assert policy.config.quant.relu_activation_grid == "unsigned"
                    assert policy.config.quant.per_channel_weights
                    policies.append(
                        {
                            "task": task,
                            "seed": seed,
                            "bits": bits,
                            "method": method + "_v2",
                            "checkpoint": str(path),
                            "checkpoint_sha256": file_sha256(path),
                        }
                    )
    manifest: dict[str, Any] = {
        "policies": policies,
        "episode_seeds": list(range(10000000, 10000100)),
        "reason": "Corrected-grid actors live in runs/v2; keep legacy signed-grid evaluations.",
        "primary_manifest_sha256": file_sha256(heldout / "frozen_manifest.json"),
    }
    manifest_path = heldout / "corrected_qat_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Corrected QAT manifest changed")
    atomic_json(manifest_path, manifest)
    result_path = heldout / "results.json"
    rows = json.loads(result_path.read_text())
    done = {(r["task"], r["seed"], r["bits"], r["method"]) for r in rows}
    for reference in policies:
        task, seed, bits, method = (reference[k] for k in ("task", "seed", "bits", "method"))
        if (task, seed, bits, method) in done:
            continue
        path = reference["checkpoint"]
        policy = load_policy(path)
        source = load_checkpoint(path)
        teacher_path = f"runs/fetch_{task}_fp32_seed{seed}/checkpoint.pt"
        teacher_source = load_checkpoint(teacher_path)
        validation = torch.load(
            Path(plan["output_dir"]) / f"{task}_seed{seed}" / "validation.pt", weights_only=False
        )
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
        inputs = policy.normalizer(validation["raw_observations"], validation["raw_goals"])
        with torch.no_grad():
            mse, kl = agreement_loss(
                policy.actor,
                torch.as_tensor(inputs),
                torch.as_tensor(validation["means"]),
                torch.as_tensor(validation["log_stds"]),
            )
        teacher_steps = 0 if method == "qat_scratch_v2" else teacher_source["total_steps"]
        rows.append(
            {
                **reference,
                **result.to_dict(),
                "evaluation_split": "heldout",
                "relu_activation_grid": "unsigned",
                "weight_granularity": "per_channel",
                "teacher_sha256": file_sha256(teacher_path),
                "teacher_steps": teacher_steps,
                "rl_steps": source["total_steps"],
                "bc_updates": 0,
                "collection_steps": 0,
                "total_training_interactions": teacher_steps + source["total_steps"],
                "validation_collection_steps": len(validation["inputs"]),
                "validation_action_mse": mse.item(),
                "validation_gaussian_kl": kl.item(),
                "agreement_inputs": "policy_normalizer(raw_observations, raw_goals)",
                "outcomes": [asdict(o) for o in outcomes],
            }
        )
        atomic_json(result_path, rows)
        print(
            f"{task} seed={seed} bits={bits} {method}: success={result.success_rate:.3f}",
            flush=True,
        )
    # Verify every original rerun actor remains byte-identical after evaluation.
    assert all(file_sha256(r["path"]) == r["sha256"] for r in inventory)
    atomic_json(
        heldout / "corrected_qat_complete.json",
        {
            "additional_policies": len(policies),
            "additional_episodes": len(policies) * 100,
            "v2_checkpoints_preserved": len(inventory),
        },
    )


if __name__ == "__main__":
    main()
