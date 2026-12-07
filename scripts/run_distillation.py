#!/usr/bin/env python3
"""Run a bounded, resumable development plan. Never evaluates held-out seeds."""

import argparse
import json

from quantrl.distillation_experiment import DistillationPlan, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/distillation/pilot.json")
    args = parser.parse_args()
    with open(args.plan) as handle:
        plan = DistillationPlan(**json.load(handle))
    run_experiment(plan)


if __name__ == "__main__":
    main()
