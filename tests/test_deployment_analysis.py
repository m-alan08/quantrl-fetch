"""Analysis-only regressions: no policy training, inference or task evaluation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_success_requires_identical_unique_seeds():
    analysis = load_script("analyze_deployment")
    ref = [{"seed": 1, "success": 1.0}, {"seed": 2, "success": 0.0}]
    actual = [{"seed": 2, "success": 1.0}, {"seed": 1, "success": 0.0}]
    assert analysis.paired_outcomes(actual, ref) == {"paired_wins": 1, "paired_losses": 1}
    with pytest.raises(ValueError, match="unique matching"):
        analysis.paired_outcomes(actual, [{"seed": 3, "success": 1.0}])
    with pytest.raises(ValueError, match="unique matching"):
        analysis.paired_outcomes([actual[0], actual[0]], ref)


def test_batch_analysis_keeps_controls_within_group_and_distinguishes_throughput():
    analysis = load_script("analyze_deployment")
    rows = []
    for group, baseline in [("original", [10.0, 20.0, 60.0]), ("supplemental", [9.0, 16.0, 70.0])]:
        for backend, times in [("ort_fp32", baseline), ("ort_int8", [12.0, 15.0, 90.0])]:
            for batch, median in zip([1, 8, 64], times, strict=True):
                rows.append(
                    {
                        "group": group,
                        "case": "reach_qat4",
                        "backend": backend,
                        "batch_size": batch,
                        "median_us": median,
                        "throughput_actions_per_second": batch * 1e6 / (median + 2),
                    }
                )
    result = analysis.batch_comparison(rows)
    q = [r for r in result if r["group"] == "original" and r["backend"] == "ort_int8"]
    assert q[0]["median_speed_ratio_vs_same_runtime_fp32"] == pytest.approx(10 / 12)
    assert q[1]["median_speed_ratio_vs_same_runtime_fp32"] == pytest.approx(20 / 15)
    assert q[2]["median_speed_ratio_vs_same_runtime_fp32"] == pytest.approx(60 / 90)
    assert q[2]["median_call_us_per_action"] == pytest.approx(90 / 64)
    assert q[2]["throughput_gain_vs_batch1"] == pytest.approx((64 / 92) / (1 / 14))
    alternate = next(
        r
        for r in result
        if r["group"] == "supplemental" and r["backend"] == "ort_int8" and r["batch_size"] == 8
    )
    assert alternate["median_speed_ratio_vs_same_runtime_fp32"] == pytest.approx(16 / 15)


def test_report_augmentation_is_idempotent_and_preserves_artifacts(tmp_path):
    report = load_script("report_deployment")
    (tmp_path / "analysis").mkdir()
    (tmp_path / "REPORT.md").write_text("# Existing report\n\nOriginal findings.\n")
    (tmp_path / "REPORT.html").write_text(
        "<html><h1>Existing report</h1><script>original()</script></html>"
    )
    (tmp_path / "analysis/FINDINGS.md").write_text("New evidence.\n")
    (tmp_path / "analysis/findings.html").write_text("<section>New evidence.</section>")
    raw = tmp_path / "benchmark_summary.csv"
    raw.write_bytes(b"unchanged,data\n")
    image = tmp_path / "plot.svg"
    image.write_bytes(b"<svg>unchanged</svg>")
    report.augment_analysis(tmp_path)
    once = [(tmp_path / name).read_bytes() for name in ["REPORT.md", "REPORT.html"]]
    report.augment_analysis(tmp_path)
    assert once == [(tmp_path / name).read_bytes() for name in ["REPORT.md", "REPORT.html"]]
    for name in ["REPORT.md", "REPORT.html"]:
        assert (tmp_path / name).read_text().count("<!-- BOUNDED_ANALYSIS_START -->") == 1
    (tmp_path / "analysis/FINDINGS.md").write_text("Revised evidence.\n")
    report.augment_analysis(tmp_path)
    assert "Revised evidence." in (tmp_path / "REPORT.md").read_text()
    assert "New evidence." not in (tmp_path / "REPORT.md").read_text()
    assert raw.read_bytes() == b"unchanged,data\n"
    assert image.read_bytes() == b"<svg>unchanged</svg>"
