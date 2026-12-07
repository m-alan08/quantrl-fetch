#!/usr/bin/env python3
"""Recompute offline validation metrics through each checkpoint's effective normalizer."""

import argparse
import json
from pathlib import Path

import torch

from quantrl.algos.bc import agreement_loss, file_sha256
from quantrl.checkpoint import load_policy
from quantrl.distillation_experiment import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/distillation_v1")
    args = parser.parse_args()
    root = Path(args.results)
    plan = json.loads((root / "plan.json").read_text())
    path = root / "results.json"
    rows = json.loads(path.read_text())
    torch.set_num_threads(1)
    for row in rows:
        if file_sha256(row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("Cannot refresh metrics for a changed checkpoint")
        policy = load_policy(row["checkpoint"])
        row.update(
            {
                "relu_activation_grid": policy.config.quant.relu_activation_grid,
                "weight_bits": policy.config.quant.weight_bits,
                "activation_bits": policy.config.quant.activation_bits,
                "per_channel_weights": policy.config.quant.per_channel_weights,
                "quantize_critics": policy.config.quant.quantize_critics,
            }
        )
        if row["method"] == "qat_scratch_historical":
            # The teacher is an agreement reference, not scratch-training initialization.
            row["teacher_steps"] = 0
        row["total_training_interactions"] = (
            row["teacher_steps"] + row["collection_steps"] + row["rl_steps"]
        )
        row["validation_collection_steps"] = plan["validation_episodes"] * 50
        if row.get("agreement_inputs") == "policy_normalizer(raw_observations, raw_goals)":
            continue
        data = torch.load(
            Path(plan["output_dir"]) / f"{row['task']}_seed{row['seed']}" / "validation.pt",
            weights_only=False,
        )
        inputs = policy.normalizer(data["raw_observations"], data["raw_goals"])
        with torch.no_grad():
            mse, kl = agreement_loss(
                policy.actor,
                torch.as_tensor(inputs),
                torch.as_tensor(data["means"]),
                torch.as_tensor(data["log_stds"]),
            )
        row["teacher_normalized_action_mse"] = row["validation_action_mse"]
        row["teacher_normalized_gaussian_kl"] = row["validation_gaussian_kl"]
        row["validation_action_mse"] = mse.item()
        row["validation_gaussian_kl"] = kl.item()
        row["agreement_inputs"] = "policy_normalizer(raw_observations, raw_goals)"
    atomic_json(path, rows)
    print(f"Refreshed effective-policy agreement for {len(rows)} rows")


if __name__ == "__main__":
    main()
