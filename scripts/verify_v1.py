#!/usr/bin/env python3
"""Verify preserved artifacts; optionally load representative frozen policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_v1 import sha


def verify(manifest, smoke=False):
    ledger = json.loads(Path(manifest).read_text())
    checked = 0
    for r in ledger["files"]:
        path = Path(r["path"])
        if not path.is_file() or path.stat().st_size != r["bytes"] or sha(path) != r["sha256"]:
            raise ValueError(f"Missing or changed artifact: {path}")
        checked += 1
    result = {"integrity_files": checked, "status": "PASS", "policy_execution": False}
    if smoke:
        import numpy as np
        import torch

        from quantrl.checkpoint import deterministic_policy_function, load_policy
        from quantrl.deployment.runtime import DeployedPolicy

        torch.set_num_threads(1)
        records = []
        for task in ["reach", "push"]:
            for relative in [
                f"runs/fetch_{task}_fp32_seed0/checkpoint.pt",
                f"runs/distillation_v1/{task}_seed0/w4/bc/checkpoint.pt",
                f"runs/distillation_v1/{task}_seed0/w4/kd_rl_seed0/checkpoint.pt",
            ]:
                policy = load_policy(relative)
                inputs = policy.normalizer(
                    np.zeros((2, policy.dimensions["observation_dim"])),
                    np.zeros((2, policy.dimensions["goal_dim"])),
                )
                action = deterministic_policy_function(policy.actor)(inputs)
                assert (
                    action.shape == (2, 4)
                    and np.isfinite(action).all()
                    and np.max(np.abs(action)) <= 1
                )
                records.append({"checkpoint": relative, "finite_bounded_actions": True})
            exported = DeployedPolicy(f"runs/deployment_ort4/{task}_qat4/ort_packed4")
            source = load_policy(exported.manifest["checkpoint"])
            with np.load(f"runs/deployment_ort4/{task}_qat4/inputs.npz") as data:
                inputs = data["inputs"][:32]
                assert np.allclose(
                    exported.normalizer(data["observations"][:32], data["goals"][:32]),
                    source.normalizer(data["observations"][:32], data["goals"][:32]),
                    rtol=0,
                    atol=0,
                )
            actual = exported(inputs)
            expected = deterministic_policy_function(source.actor)(inputs)
            maximum = float(np.max(np.abs(actual - expected)))
            assert maximum <= 1e-4, (task, maximum)
            records.append(
                {
                    "export": str(exported.path),
                    "inputs": 32,
                    "max_abs_error": maximum,
                    "tolerance": 1e-4,
                }
            )
        result.update(
            policy_execution=True,
            smoke=records,
            scope="Load/action/parity smoke only; no retraining or closed-loop success estimate.",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="results/v1_release/artifact_manifest.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.manifest, args.smoke)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
