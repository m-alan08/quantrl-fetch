#!/usr/bin/env python3
"""Read-only numerical/provenance audit of saved V1 research; no policy execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quantrl.eval.stats import bootstrap_confidence_interval


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def audit(output):
    checks = []
    hashes = {}

    def check(name, passed, detail=None):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    def verify(path, expected):
        if path not in hashes:
            hashes[path] = sha(path)
        check("sha256:" + path, hashes[path] == expected)

    original = load("results/distillation_v1/audit.json")["checkpoints"]
    original += load("results/distillation_v1/v2_checkpoint_audit.json")
    for row in original:
        verify(row["path"], row["sha256"])
    check("158 distinct original checkpoints", len({r["path"] for r in original}) == 158)
    historical = []
    for summary in sorted(Path("results").glob("*summary.*")):
        if "extended" in summary.name or "disturbance" in summary.name:
            continue
        if summary.suffix == ".csv":
            frame = pd.read_csv(summary)
        elif summary.suffix == ".json":
            frame = pd.DataFrame(load(summary))
        else:
            continue
        raw_path = Path(
            str(summary).replace("_summary.csv", ".csv").replace("_summary.json", ".csv")
        )
        if not raw_path.exists() or "metric" not in frame:
            continue
        raw = pd.read_csv(raw_path)
        keys = [
            k
            for k in (
                "env_id",
                "name",
                "method",
                "bits",
                "weight_bits",
                "activation_bits",
                "target",
                "weight_granularity",
                "relu_activation_grid",
            )
            if k in frame and k in raw
        ]
        for _, row in frame.iterrows():
            group = raw
            for key in keys:
                group = group[group[key] == row[key]]
            metric = row["metric"]
            if metric not in group:
                continue
            actual = float(group[metric].mean())
            check(
                f"{summary}:{metric}:{tuple(row[k] for k in keys)}",
                math.isclose(actual, float(row["mean"]), abs_tol=1e-10),
                {"rows": len(group), "computed": actual, "saved": float(row["mean"])},
            )
            if all(k in row for k in ["ci_low", "ci_high"]):
                low, high = bootstrap_confidence_interval(group[metric].to_numpy())
                check(
                    "historical seed bootstrap",
                    math.isclose(low, float(row["ci_low"]), abs_tol=1e-10)
                    and math.isclose(high, float(row["ci_high"]), abs_tol=1e-10),
                )
        historical.append({"summary": str(summary), "raw": str(raw_path), "rows": len(raw)})
    rows = load("results/distillation_v1/heldout/results.json")
    for r in rows:
        outcomes = r["outcomes"]
        check(
            f"KD outcomes:{r['task']}:{r['seed']}:{r['bits']}:{r['method']}",
            len(outcomes) == r["episodes"] == 100
            and math.isclose(
                np.mean([o["success"] for o in outcomes]), r["success_rate"], abs_tol=1e-12
            )
            and math.isclose(
                np.mean([o["final_distance"] for o in outcomes]),
                r["mean_final_distance"],
                abs_tol=1e-12,
            ),
        )
        verify(r["checkpoint"], r["checkpoint_sha256"])
        check(
            "KD held-out seed range",
            {o["seed"] for o in outcomes} == set(range(10000000, 10000100)),
        )
    kd = pd.DataFrame([{k: v for k, v in r.items() if k != "outcomes"} for r in rows])
    kd_summary = pd.read_csv("results/distillation_v1/heldout/summary.csv")
    for _, r in kd_summary.iterrows():
        group = kd[(kd.task == r.task) & (kd.bits == r.bits) & (kd.method == r.method)]
        check(
            "KD grouped mean/std/seeds",
            len(group) == r.n_seeds == 3
            and math.isclose(group.success_rate.mean(), r.success_rate, abs_tol=1e-12)
            and math.isclose(group.success_rate.std(), r.success_rate_std, abs_tol=1e-12),
        )
        low, high = bootstrap_confidence_interval(group.success_rate.to_numpy())
        check(
            "KD seed bootstrap interval",
            math.isclose(low, r.success_rate_seed_bootstrap_low, abs_tol=1e-12)
            and math.isclose(high, r.success_rate_seed_bootstrap_high, abs_tol=1e-12),
        )
    for contrast in load("results/distillation_v1/heldout/paired_comparisons.json"):
        first, second = contrast["contrast"].split(" - ")
        subset = kd[(kd.task == contrast["task"]) & (kd.bits == contrast["bits"])]
        a = subset[subset.method == first].set_index("seed").success_rate
        b = subset[subset.method == second].set_index("seed").success_rate
        values = (a - b).sort_index().to_numpy()
        lo, hi = bootstrap_confidence_interval(values)
        check(
            "paired seed contrast and bootstrap",
            math.isclose(float(values.mean()), contrast["mean_difference"], abs_tol=1e-12)
            and math.isclose(lo, contrast["seed_bootstrap_low"], abs_tol=1e-12)
            and math.isclose(hi, contrast["seed_bootstrap_high"], abs_tol=1e-12),
        )
    per_seed = pd.read_csv("results/distillation_v1/heldout/per_seed.csv")
    for _, r in per_seed.iterrows():
        z = 1.959963984540054
        n = r.episodes
        p = r.success_rate
        den = 1 + z * z / n
        center = (p + z * z / (2 * n)) / den
        radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        check(
            "Wilson conditional interval",
            math.isclose(max(0, center - radius), r.success_wilson_low, abs_tol=1e-12)
            and math.isclose(min(1, center + radius), r.success_wilson_high, abs_tol=1e-12),
        )
    datasets = []
    for path in sorted(Path("results/distillation_v1").glob("*dataset.json")):
        d = load(path)
        verify(d["teacher"], d["teacher_sha256"])
        train = set(d["train_seeds"])
        valid = set(d["validation_seeds"])
        check(
            "train/validation/heldout seed separation",
            not (train & valid) and not ((train | valid) & set(range(10000000, 10000100))),
        )
        for key in ("train_file", "validation_file"):
            hashes[d[key]] = sha(d[key])
        datasets.append({"manifest": str(path), **d})
    bench = pd.read_csv("results/deployment_report/benchmark_summary.csv")
    timed_calls = 0
    workers = 0
    deploy_scenarios: set[tuple[str, int]] = set()
    heldout_count = 0
    for root in (Path("results/deployment"), Path("results/deployment_ort4")):
        exports = load(root / "exports.json")
        for e in exports:
            verify(e["checkpoint"], e["checkpoint_sha256"])
            for name, h in e["files"].items():
                verify(str(Path(e["artifact"]) / name), h)
        for path in sorted((root / "workers/heldout").glob("*.json")):
            d = load(path)
            outcomes = d["outcomes"]
            heldout_count += len(outcomes)
            check(
                "deployment held-out aggregate",
                len(outcomes) == d["episodes"] == 100
                and math.isclose(
                    np.mean([o["success"] for o in outcomes]), d["success_rate"], abs_tol=1e-12
                )
                and math.isclose(
                    np.mean([o["final_distance"] for o in outcomes]),
                    d["mean_final_distance"],
                    abs_tol=1e-12,
                ),
            )
            task = path.name.split("_")[0]
            deploy_scenarios.update((task, o["seed"]) for o in outcomes)
            check(
                "deployment held-out seed range",
                {o["seed"] for o in outcomes} == set(range(12000000, 12000100)),
            )
        for path in sorted((root / "workers/bench").glob("*.json")):
            d = load(path)
            workers += 1
            for b in d["batches"]:
                values = np.array(b["durations_ns"]) / 1000
                timed_calls += len(values)
                check(
                    "worker timing quantiles",
                    all(
                        math.isclose(float(np.percentile(values, q)), float(b[k]), abs_tol=1e-9)
                        for q, k in [(50, "median_us"), (95, "p95_us"), (99, "p99_us")]
                    ),
                )
                check(
                    "worker throughput",
                    math.isclose(
                        b["batch_size"] * 1e6 / values.mean(),
                        b["throughput_actions_per_second"],
                        rel_tol=1e-12,
                    ),
                )
        for _, r in bench[bench.group == root.name].iterrows():
            paths = list((root / "workers/bench").glob(f"{r['case']}__{r.backend}__*.json"))
            values = np.concatenate(
                [
                    np.array(b["durations_ns"]) / 1000
                    for path in paths
                    for b in load(path)["batches"]
                    if b["batch_size"] == r.batch_size
                ]
            )
            check(
                "pooled benchmark aggregate",
                len(values) == r.calls
                and all(
                    math.isclose(float(np.percentile(values, q)), float(r[k]), abs_tol=1e-9)
                    for q, k in [(50, "median_us"), (95, "p95_us"), (99, "p99_us")]
                ),
            )
    dist_scenarios = {(r["task"], o["seed"]) for r in rows for o in r["outcomes"]}
    check("distillation count", sum(len(r["outcomes"]) for r in rows) == 10200)
    check("deployment count", heldout_count == 6900)
    check("timed calls", timed_calls == 168300)
    payload = {
        "status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
        "checks": checks,
        "historical_tables": historical,
        "datasets": datasets,
        "verified_hashes": hashes,
        "structure": {
            "distillation_policy_evaluations": len(rows),
            "distillation_rollouts": 10200,
            "distillation_unique_task_seed_pairs": len(dist_scenarios),
            "distillation_training_seeds": sorted(set(r["seed"] for r in rows)),
            "deployment_rollouts": heldout_count,
            "deployment_unique_task_seed_pairs": len(deploy_scenarios),
            "deployment_training_seeds": [0],
            "combined_unique_task_seed_pairs": len(dist_scenarios | deploy_scenarios),
            "independence_note": (
                "Task/seed identities repeat across policies, training seeds and backends; "
                "unique identifiers are not proof of statistical independence."
            ),
            "timed_calls": timed_calls,
            "benchmark_workers": workers,
        },
        "distillation_summary": kd_summary.to_dict(orient="records"),
        "historical_success": [
            dict(task=task, **r)
            for task in ("reach", "push")
            for r in pd.read_csv(f"results/phase4_fetch_{task}_sweep_summary.csv")
            .query("metric == 'success_rate'")
            .to_dict(orient="records")
        ],
        "deployment_summary": bench.to_dict(orient="records"),
    }
    output.mkdir(parents=True, exist_ok=True)

    # Replace pandas missing values without truncating numeric precision.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    (output / "scientific_audit.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{payload['status']}: {len(checks)} checks; "
        f"{sum(not c['passed'] for c in checks)} failures; structure={payload['structure']}"
    )
    if payload["status"] != "PASS":
        print([c for c in checks if not c["passed"]])
        raise SystemExit(1)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v1_release"))
    args = parser.parse_args()
    audit(args.output)


if __name__ == "__main__":
    main()
