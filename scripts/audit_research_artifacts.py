#!/usr/bin/env python3
"""Read-only inventory and arithmetic verification of historical research artifacts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import torch

from quantrl.algos.bc import file_sha256
from quantrl.checkpoint import load_policy
from quantrl.config import load_config
from quantrl.distillation_experiment import atomic_json


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    torch.set_num_threads(1)
    destination = Path("results/distillation_v1/audit.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    inventory = []
    for directory in ("src", "scripts", "tests", "configs", "docs", "results", "assets"):
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file() and "__pycache__" not in str(path) and path != destination:
                inventory.append(
                    {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}
                )
    checkpoints = []
    # Top-level trained research runs; nested smoke caches are counted separately.
    for path in sorted(Path("runs").glob("*/checkpoint.pt")):
        try:
            policy = load_policy(path)
            config_path = path.parent / "config.json"
            if config_path.exists():
                load_config(config_path)
            checkpoints.append(
                {
                    "path": str(path),
                    "sha256": file_sha256(path),
                    "config": policy.config.to_dict(),
                    "dimensions": policy.dimensions,
                    "quantizers_initialized": {
                        k: bool(v)
                        for k, v in policy.actor.state_dict().items()
                        if k.endswith(".initialized")
                    },
                }
            )
        except Exception as error:
            checkpoints.append({"path": str(path), "error": repr(error)})
    comparisons = []
    for task in ("reach", "push"):
        raw = pd.read_csv(f"results/phase4_fetch_{task}_sweep.csv")
        summary = pd.read_csv(f"results/phase4_fetch_{task}_sweep_summary.csv")
        for _, row in summary[summary.metric == "success_rate"].iterrows():
            subset = raw[(raw.method == row.method) & (raw.bits == row.bits)]
            mean = float(subset.success_rate.mean())
            comparisons.append(
                {
                    "task": task,
                    "method": row.method,
                    "bits": int(row.bits),
                    "seed_count": len(subset),
                    "computed_mean": mean,
                    "saved_mean": row["mean"],
                    "matches": abs(mean - row["mean"]) < 1e-12,
                }
            )
    atomic_json(
        destination,
        {
            "git_head": git("rev-parse", "HEAD"),
            "branches": git("branch", "-a"),
            "history": git("log", "--all", "--format=%h %s"),
            "inventory": inventory,
            "checkpoints": checkpoints,
            "historical_success_verification": comparisons,
            "run_file_count": sum(p.is_file() for p in Path("runs").rglob("*")),
            "run_bytes": sum(p.stat().st_size for p in Path("runs").rglob("*") if p.is_file()),
        },
    )
    print(
        f"{len(checkpoints)} checkpoints audited; "
        f"{sum(c['matches'] for c in comparisons)}/{len(comparisons)} historical means match"
    )


if __name__ == "__main__":
    main()
