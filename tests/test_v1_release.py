"""Public-data release regressions; no policy loading, training or rollouts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results/v1_release"


def read(path):
    return json.loads((ROOT / path).read_text())


def test_distillation_summary_matches_saved_outcomes():
    summary = read("results/v1_release/results_summary.json")
    raw = read("results/distillation_v1/heldout/results.json")
    for row in summary["distillation"]:
        group = [r for r in raw if all(r[k] == row[k] for k in ["task", "bits", "method"])]
        actual = sum(o["success"] for r in group for o in r["outcomes"]) / sum(
            len(r["outcomes"]) for r in group
        )
        assert len(group) == row["n_seeds"] == 3
        assert abs(actual - row["success_rate"]) < 1e-12
    identities = {(r["task"], o["seed"]) for r in raw for o in r["outcomes"]}
    assert len(identities) == summary["structure"]["distillation_unique_task_seed_pairs"] == 200


def test_deployment_summary_preserves_exact_comparisons():
    rows = read("results/v1_release/results_summary.json")["deployment"]
    with (ROOT / "results/deployment_report/analysis/precision_comparison.csv").open() as stream:
        original = list(csv.DictReader(stream))
    assert len(rows) == len(original) == 69
    for r, saved in zip(rows, original, strict=True):
        assert (r["group"], r["case"], r["backend"]) == (
            saved["group"],
            saved["case"],
            saved["backend"],
        )
        for k in ["median_us", "success_rate", "serialized_bytes"]:
            assert abs(r[k] - float(saved[k])) < 1e-10
    regression = next(r for r in rows if r["case"] == "push_fp32" and r["backend"] == "coreml_w4")
    assert regression["success_rate"] == 0.87 and regression["reference_success_rate"] == 1


def test_standalone_report_has_figures_videos_and_caveats():
    page = (RELEASE / "REPORT.html").read_text()
    markdown = (RELEASE / "REPORT.md").read_text()
    assert page.count("data:video/mp4;base64,") == 5
    assert page.count("data:image/png;base64,") == 11
    assert "<script src=" not in page and "<link " not in page
    for phrase in [
        "13 paired losses",
        "400 task/seed",
        "execution-time",
        "not a task-preserving replacement",
    ]:
        assert phrase in page and phrase in markdown
    figures = read("results/v1_release/results_summary.json")["figures"]
    assert len(figures) == 11
    for r in figures:
        assert (RELEASE / r["file"]).read_bytes().startswith(b"\x89PNG")
        assert "<svg" in (RELEASE / Path(r["file"]).with_suffix(".svg")).read_text()


def test_original_checkpoint_and_bundle_manifest_contracts():
    files = {r["path"]: r for r in read("results/v1_release/artifact_manifest.json")["files"]}
    original = read("results/distillation_v1/audit.json")["checkpoints"] + read(
        "results/distillation_v1/v2_checkpoint_audit.json"
    )
    assert len(original) == 158
    for r in original:
        assert files[r["path"]]["sha256"] == r["sha256"]
    bundle = read("results/v1_release/representative_bundle.json")
    assert bundle["member_hashes_verified"]
    for r in bundle["files"]:
        path = Path(r["path"])
        assert not path.is_absolute() and ".." not in path.parts
        assert r["sha256"] == files[r["path"]]["sha256"]
