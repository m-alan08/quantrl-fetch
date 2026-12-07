#!/usr/bin/env python3
"""Run a bounded, resumable development plan. Never evaluates held-out seeds."""

import argparse
import json
import traceback
from pathlib import Path

from quantrl.distillation_experiment import DistillationPlan, atomic_json, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/distillation/pilot.json")
    args = parser.parse_args()
    with open(args.plan) as handle:
        plan = DistillationPlan(**json.load(handle))
    try:
        run_experiment(plan)
    except Exception:
        # Keep failed invocations alongside successful and unfavorable outcomes.
        destination = Path(plan.results_dir) / "failures.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        failures = json.loads(destination.read_text()) if destination.exists() else []
        failures.append({"plan": args.plan, "traceback": traceback.format_exc()})
        atomic_json(destination, failures)
        raise


if __name__ == "__main__":
    main()
