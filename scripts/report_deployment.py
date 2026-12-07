#!/usr/bin/env python3
"""Build deployment benchmark summaries and a self-contained interactive report."""

from __future__ import annotations

# ruff: noqa: E501 -- Embedded report prose and HTML/JS expressions are kept intact.
import argparse
import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def augment_analysis(output: Path) -> None:
    """Update report prose only; do not regenerate original measurements or plots."""
    markdown = output / "analysis/FINDINGS.md"
    rich = output / "analysis/findings.html"
    if not markdown.exists() or not rich.exists():
        return
    start, end = "<!-- BOUNDED_ANALYSIS_START -->", "<!-- BOUNDED_ANALYSIS_END -->"
    pattern = re.escape(start) + r".*?" + re.escape(end)
    for name, content, heading in (
        (
            "REPORT.md",
            "## Bounded explanation of the deployment results\n\n" + markdown.read_text(),
            "\n",
        ),
        ("REPORT.html", rich.read_text(), "</h1>"),
    ):
        path = output / name
        original = path.read_text()
        replacement = start + "\n" + content + "\n" + end
        if match := re.search(pattern, original, flags=re.DOTALL):
            updated = original[: match.start()] + replacement + original[match.end() :]
        else:
            position = original.index(heading) + len(heading)
            updated = original[:position] + "\n" + replacement + "\n" + original[position:]
        path.write_text(updated)


def family(backend):
    return (
        "ONNX Runtime"
        if backend.startswith("ort")
        else (
            "MLX Metal"
            if backend.startswith("mlx")
            else ("Core ML CPU" if backend.startswith("coreml") else "PyTorch CPU")
        )
    )


def build(roots):
    records = []
    eval_rows = []
    profiles = []
    exports_all = []
    failures = []
    for root in roots:
        group = root.name
        exports = json.loads((root / "exports.json").read_text())
        failures.extend(
            [{**r, "group": group} for r in json.loads((root / "failures.json").read_text())]
        )
        for item in exports:
            key = item["case"] + "__" + item["backend"]
            base = {**item, "group": group, "family": family(item["backend"])}
            exports_all.append(base)
            benchmarks = [
                json.loads(p.read_text()) for p in (root / "workers/bench").glob(key + "__*.json")
            ]
            profile_path = root / "workers/profile" / f"{key}__0.json"
            profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
            if profile:
                raw = list((root / "workers/profile").glob(key + "__0_*.json"))
                if raw:
                    events = json.loads(raw[0].read_text())
                    profile["operand_type_evidence"] = [
                        {
                            "op": e.get("args", {}).get("op_name"),
                            "inputs": e.get("args", {}).get("input_type_shape"),
                            "outputs": e.get("args", {}).get("output_type_shape"),
                        }
                        for e in events
                        if e.get("cat") == "Node"
                    ]
                profiles.append({**base, **profile})
            for batch in [1, 8, 64]:
                selected = [
                    (r, b) for r in benchmarks for b in r["batches"] if b["batch_size"] == batch
                ]
                if not selected:
                    continue
                values = np.concatenate([np.asarray(b["durations_ns"]) for _, b in selected]) / 1000
                medians = [b["median_us"] for _, b in selected]
                row = {
                    k: base[k]
                    for k in [
                        "group",
                        "case",
                        "task",
                        "backend",
                        "family",
                        "source_weight_bits",
                        "source_activation_bits",
                        "weight_storage_bits",
                        "activation_operands",
                        "accumulation",
                        "arithmetic",
                        "dequantization",
                        "compiled",
                        "artifact",
                        "serialized_bytes",
                        "logical_array_bytes",
                        "parity_class",
                        "parity_threshold_pass",
                    ]
                }
                row.update(
                    {
                        "batch_size": batch,
                        "calls": len(values),
                        "median_us": float(np.median(values)),
                        "p95_us": float(np.percentile(values, 95)),
                        "p99_us": float(np.percentile(values, 99)),
                        "throughput_actions_per_second": float(batch * 1e6 / values.mean()),
                        "repeat_medians_us": medians,
                        "repeat_median_std_us": float(np.std(medians, ddof=1))
                        if len(medians) > 1
                        else 0.0,
                        "cold_process_to_first_action_median_ms": float(
                            np.median([r["process_start_to_first_action_ms"] for r, _ in selected])
                        ),
                        "load_median_ms": float(
                            np.median([r["runtime_load_ms"] for r, _ in selected])
                        ),
                        "first_action_median_ms": float(
                            np.median([r["first_action_ms"] for r, _ in selected])
                        ),
                        "rss_after_load_median_bytes": float(
                            np.median([r["rss_after_first_action_bytes"] for r, _ in selected])
                        ),
                        "peak_rss_median_bytes": float(
                            np.median([r["peak_rss_bytes"] for r, _ in selected])
                        ),
                        "preprocess_inference_median_us": float(
                            np.median(
                                [r["preprocess_and_inference"]["median_us"] for r, _ in selected]
                            )
                        ),
                        "max_action_error": item["parity"]["representative"]["max_abs_error"],
                        "action_mse": item["parity"]["representative"]["action_mse"],
                        "optimized_ops": profile.get("optimized_ops", []),
                        "optimized_initializer_bytes": profile.get("initializer_bytes"),
                        "optimized_initializer_types": profile.get("initializer_types", []),
                    }
                )
                records.append(row)
            for stage in ["development", "heldout"]:
                path = root / "workers" / stage / f"{key}__0.json"
                if path.exists():
                    result = json.loads(path.read_text())
                    eval_rows.append(
                        {
                            k: base[k]
                            for k in [
                                "group",
                                "case",
                                "task",
                                "backend",
                                "family",
                                "source_weight_bits",
                                "weight_storage_bits",
                            ]
                        }
                        | result
                    )
    return records, eval_rows, exports_all, profiles, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots", nargs="+", default=["results/deployment", "results/deployment_ort4"]
    )
    parser.add_argument("--output", default="results/deployment_report")
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Insert saved bounded analysis without regenerating data or plots",
    )
    args = parser.parse_args()
    if args.analysis_only:
        augment_analysis(Path(args.output))
        return
    roots = [Path(p) for p in args.roots if (Path(p) / "exports.json").exists()]
    rows, evaluations, exports, profiles, failures = build(roots)
    if not rows:
        raise ValueError("No actual benchmark measurements")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        artifact = Path(row["artifact"])
        backend = row["backend"]
        descriptor = json.loads((artifact / "deployment.json").read_text())
        row["serialized_bytes"] = (
            Path(descriptor["checkpoint"]).stat().st_size
            if backend == "torch_reference"
            else sum((artifact / name).stat().st_size for name in descriptor["files"])
        ) + (artifact / "deployment.json").stat().st_size
        if backend.startswith("coreml_"):
            row["encoded_weight_bytes"] = sum(
                p.stat().st_size for p in (artifact / "actor.mlpackage").rglob("*.bin")
            )
            row["resident_weight_bytes"] = None
            row["resident_footprint_note"] = (
                "Core ML residency/prepacking opaque; measure process RSS separately"
            )
        elif backend.startswith("ort_"):
            import onnx

            model = onnx.load(artifact / "actor.onnx")
            row["encoded_weight_bytes"] = sum(len(t.raw_data) for t in model.graph.initializer)
            row["resident_weight_bytes"] = None
            row["resident_footprint_note"] = (
                "Initializer bytes known; allocator/prepacking residency opaque"
            )
        else:
            row["encoded_weight_bytes"] = row["logical_array_bytes"]
            if backend == "packed4_load_fp32":
                spec = json.loads((artifact / "manifest.json").read_text())
                row["resident_weight_bytes"] = sum(
                    (np.prod(s["shape"]) + s["shape"][0]) * 4 for s in spec["layers"]
                )
            elif backend == "torch_int8":
                spec = json.loads((artifact / "manifest.json").read_text())
                row["resident_weight_bytes"] = row["logical_array_bytes"] + sum(
                    s["shape"][0] * 8 for s in spec["layers"]
                )
            elif backend == "torch_reference":
                row["resident_weight_bytes"] = None
            else:
                row["resident_weight_bytes"] = row["logical_array_bytes"]
            row["resident_footprint_note"] = (
                "Retained parameter/scale/bias payload, not allocator or total process physical memory"
            )
    frame = pd.DataFrame(rows)
    for index, row in frame.iterrows():
        own = frame[
            (frame["group"] == row["group"])
            & (frame.case == row.case)
            & (frame.batch_size == row.batch_size)
            & (
                frame.backend
                == (
                    "ort_fp32"
                    if row.backend.startswith("ort")
                    else (
                        "mlx_fp32"
                        if row.backend.startswith("mlx")
                        else ("coreml_fp32" if row.backend.startswith("coreml") else "torch_fp32")
                    )
                )
            )
        ]
        frame.loc[index, "speedup_vs_same_runtime_fp32"] = (
            float(own.iloc[0].median_us / row.median_us) if len(own) else None
        )
    eval_frame = pd.DataFrame(evaluations)
    final = eval_frame[eval_frame.stage == "heldout"] if not eval_frame.empty else pd.DataFrame()
    if not final.empty:
        merge = final[
            ["group", "artifact", "success_rate", "mean_return", "mean_final_distance"]
        ].copy()
        frame = frame.merge(merge, on=["group", "artifact"], how="left")
    serialized = frame.astype(object).where(pd.notna(frame), None).to_dict("records")
    dump(out / "benchmark_summary.json", serialized)
    frame.to_csv(out / "benchmark_summary.csv", index=False)
    dump(out / "closed_loop.json", evaluations)
    if evaluations:
        pd.DataFrame(
            [{k: v for k, v in r.items() if k not in ["outcomes"]} for r in evaluations]
        ).to_csv(out / "closed_loop.csv", index=False)
        pd.DataFrame(
            [
                {
                    "group": r["group"],
                    "case": r["case"],
                    "backend": r["backend"],
                    "stage": r["stage"],
                    **o,
                }
                for r in evaluations
                for o in r["outcomes"]
            ]
        ).to_csv(out / "episodes.csv", index=False)
    dump(out / "failures.json", failures)
    # Raw kernel/profile evidence is retained separately from timing workers.
    dump(
        out / "kernel_evidence.json",
        [
            {
                k: r[k]
                for k in [
                    "group",
                    "case",
                    "backend",
                    "kernel_events",
                    "optimized_ops",
                    "initializer_types",
                    "operand_type_evidence",
                ]
                if k in r
            }
            for r in profiles
        ],
    )
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    colors = {
        "PyTorch CPU": "#59636b",
        "ONNX Runtime": "#267d84",
        "MLX Metal": "#b07825",
        "Core ML CPU": "#303c61",
    }
    cases = list(dict.fromkeys(frame.case))
    figures = []

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(out / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)
        svg = (out / f"{name}.svg").read_text()
        figures.append((name, "<svg" + svg.split("<svg", 1)[1]))

    single = frame[frame.batch_size == 1]
    for metric, label, name in [
        ("median_us", "Median latency (µs)", "precision_latency"),
        ("serialized_bytes", "Deployment size (bytes)", "precision_footprint"),
    ] + (
        [("success_rate", "Held-out success rate", "precision_success")] if not final.empty else []
    ):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), squeeze=False)
        for ax, case in zip(axes.flat, cases, strict=False):
            selected = single[(single.case == case) & (single.backend != "torch_reference")]
            for fam, g in selected.groupby("family"):
                ax.scatter(
                    g.weight_storage_bits, g[metric], color=colors[fam], label=fam, s=24, alpha=0.8
                )
            ax.set(
                title=case,
                xlabel="Weight storage (bits)",
                ylabel=label,
                xticks=[4, 8, 16, 32],
            )
            ax.grid(alpha=0.18)
            if metric == "success_rate":
                ax.set_ylim(-0.03, 1.05)
            else:
                ax.set_yscale("log")
        for ax in list(axes.flat)[len(cases) :]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4)
        fig.suptitle(label + " · source checkpoint fixed within each panel", fontsize=12)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        save(fig, name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    chosen = [
        "torch_fp32",
        "torch_int8",
        "torchscript_fp32",
        "ort_fp32",
        "ort_int8",
        "ort_packed4",
        "mlx_fp32",
        "mlx_packed4",
    ]
    for ax, case in zip(axes, ["reach_qat4", "push_qat4"], strict=True):
        for backend in chosen:
            selected = frame[(frame.case == case) & (frame.backend == backend)]
            if backend.startswith("ort") and "deployment_ort4" in set(selected["group"]):
                selected = selected[selected["group"] == "deployment_ort4"]
            if selected.empty:
                continue
            ax.plot(selected.batch_size, selected.median_us, "o-", label=backend)
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Batch size (policies)",
            ylabel="Median host-to-host latency (µs)",
            title=case,
        )
        ax.grid(alpha=0.18)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "batch_sensitivity")
    heldout_count = sum(r["episodes"] for r in evaluations if r["stage"] == "heldout")
    approximate = [e for e in exports if not e["parity_threshold_pass"]]
    unresolved = sum(not bool(f.get("resolved_by")) for f in failures)
    lines = []
    for case in cases:
        selected = single[
            (single.case == case)
            & (
                single.backend.isin(
                    [
                        "torch_fp32",
                        "torch_int8",
                        "ort_fp32",
                        "ort_int8",
                        "ort_packed4",
                        "mlx_packed4",
                    ]
                )
            )
        ]
        text = "; ".join(
            f"{r.backend} {r.median_us:.1f} µs"
            for _, r in selected.iterrows()
            if r["group"] == "deployment" or r.backend == "ort_packed4"
        )
        lines.append(f"- {case}: {text}.")
    findings = []
    for case in ("reach_qat4", "push_qat4"):
        g = single[(single.case == case) & (single["group"] == "deployment_ort4")]
        if not g.empty:
            f32 = g[g.backend == "ort_fp32"].iloc[0]
            for backend in ("ort_int8", "ort_packed4"):
                q = g[g.backend == backend].iloc[0]
                findings.append(
                    f"- {case}, {backend}: {f32.serialized_bytes / q.serialized_bytes:.2f}x "
                    f"smaller serialized deployment; {f32.median_us / q.median_us:.2f}x "
                    f"batch-1 median speed ratio versus paired ONNX FP32 "
                    f"({q.median_us:.2f} vs {f32.median_us:.2f} µs). "
                    f"Normalization + inference: {q.preprocess_inference_median_us:.2f} "
                    f"vs {f32.preprocess_inference_median_us:.2f} µs."
                )
    findings_text = "\n".join(findings)
    sources = """- [ONNX Runtime quantization and low-bit operators](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [MLX quantized_matmul](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html)
- [MLX numerical precision](https://ml-explore.github.io/mlx/build/html/usage/precision.html)
- [MLX TF32 configuration](https://ml-explore.github.io/mlx/build/html/usage/environment_variables.html)
- [Core ML weight compression semantics](https://apple.github.io/coremltools/source/coremltools.optimize.coreml.quantization.html)"""
    report = f"""# Actual low-precision robotic-policy inference on Apple M5

## Evidence and conclusion

No policies were retrained. This report contains {len(exports)} exported runtime/source
pairs, {int(frame.calls.sum()):,} timed inference calls across all batches, and
{heldout_count:,} held-out closed-loop episodes. Batch size 1 is the primary metric.
Runtime effects and precision effects must be separated: a fast ONNX integer policy
versus eager PyTorch is not proof that integer arithmetic caused the speedup.
Use the same-runtime FP32 ratio in benchmark_summary.csv for that comparison.
Packed storage can reduce model bytes while host overhead and dequantization erase
latency benefits; GPU transfer/synchronization can dominate these small MLPs.
No INT4 ALU, Neural Engine, energy or physical-robot claim is made.

{chr(10).join(lines)}

## Does quantization help in practice?

{findings_text}

Speed ratios above 1 mean lower measured median latency; below 1 mean a slowdown.
The supplemental INT8 gains are not reproduced by the primary timing group: its
INT8 calls were slightly slower than its FP32 controls on both 4-bit actors. This
ordering reversal is direct evidence against claiming a reliable small speedup.
Different randomized process rounds on an interactive Mac remain sensitive to OS
load, frequency and temperature. Packed INT4 primarily helps file/tensor
storage here. A fast runtime matters more than lowering weight bits for batch 1.
A GPU packed-weight gain against its own float baseline does not make it faster
than the optimized CPU path. End-to-end preprocessing further reduces practical
latency differences. Model weights are small relative to 16 GiB unified memory and
runtime-library RSS, so storage savings alone do not establish a system-memory benefit.
No confidence/significance claim is made from three timing repetitions.
For the tested single-robot host boundary, the practical recommendation is the
small, optimized ONNX CPU FP32 export when latency is the priority. INT8 and packed
INT4 are useful storage options with preserved policy behavior, but this study does
not demonstrate a dependable low-bit latency benefit on M5. This conclusion does
not extend to GPU-resident batches or an integer-only embedded deployment target.

![Precision versus latency](precision_latency.png)

## Exactly what executes

- `torch_reference`: unchanged research FP32/fake-quantization actor. Its training
  checkpoint includes critics/optimizers; its file size and cold load are not a fair
  deployment-size baseline. `torch_fp32` is the slim, pre-baked fair eager baseline.
- `torch_fp32`, `torchscript_fp32`, `ort_fp32`, `coreml_fp32`, `mlx_fp32`:
  pre-baked weights, original FP32 activation-grid operations, ReLU and tanh(mean).
  The unused stochastic log-std outputs are removed uniformly from exports.
  Reference actors keep them. MLX uses full float32 matmul with TF32 disabled.
- `torch_int8`, `ort_int8`: original trained 4/5/8-bit numerical grids are represented
  in INT8 containers. Integer dot products accumulate to INT32; scaling, FP32 bias,
  ReLU and tanh use floating point. A 4-bit source here still executes INT8, not INT4.
  Torch's unsigned-eight-bit offset correction uses an INT64 sum buffer in this
  implementation, after the INT32 dot; ONNX correction is INT32. Other elementwise
  precision remains as stated. Runtime traces prove the selected primitive, not a
  particular ISA instruction. PyTorch `_int_mm` is a private API with portability risk.
- `mlx_packed4`: packed uint32 nibble weights, repeated original per-output scales,
  affine offset -7*scale and zero padding to 64-element groups. Metal consumes packed
  weights via quantized_matmul with FP32 activations. No alternate PTQ recipe is used.
- `ort_packed4`: original 4-bit weights in 32-element packed blocks; original K,
  zero point 8, identical per-output scales repeated across blocks. MatMulNBits
  accuracy_level=0 uses FP32 activations. Matching ORT 1.32.0 source and local stack
  samples verify execution-time dequantization with FP32 FMA at B1 and tiled FP32
  SGEMM at B64, not native INT4 integer arithmetic. Isolated allocator/prepacking
  memory is unmeasured; see the bounded analysis for kernel evidence.
- `packed4_load_fp32`: compressed storage unpacked to full FP32 at load, then ordinary
  FP32 inference. It demonstrates storage savings without low-precision arithmetic.
- FP16 exports store half-precision parameters/operand graphs. Accumulation and
  internal promotions are runtime-dependent. ORT optimized graph initializer types
  and kernel events are in kernel_evidence.json. Do not infer execution precision
  solely from graph input types. In these measured CPU profiles, ORT FP16
  FusedGemm calls expose FLOAT (FP32) inputs/outputs and precision-conversion Casts;
  this is not evidence of native FP16 matmul acceleration. Core ML uses CPU_ONLY; placement and CPU thread
  scheduling are controlled by Core ML, with no Neural Engine acceleration claim.
- `coreml_w4` is explicitly **new Core ML weight-only PTQ of the FP32 teacher**, with
  floating-point runtime computation. It does not preserve the QAT scheme and is
  never substituted for the trained 4-bit actor. Its errors and failures are retained.

{len(approximate)} exports exceed the fixed 1e-4 maximum representative action-error
check. They remain labeled approximations, not numerically faithful replacements.
FP16 arithmetic can cross discrete QAT activation boundaries and change actions
substantially. Default MLX TF32 diagnostic failures are retained in probes.json;
full-float32 configuration was fixed before benchmarks and held-out evaluation.

## Measurement method and limits

The failure ledger retains {len(failures)} initial profiling-harness invocations
that could not write into a missing output directory. A regression-tested fix
created the directory before profiling, and the successful repeated profiles are
linked via `resolved_by`. Unresolved failures: {unresolved}. No export or closed-loop
runtime failure was discarded. Timing and held-out policies were not rerun to
select favorable results.

Raw per-call times live under each results root's workers/bench directory. Three
fresh process repetitions, randomized backend order, 100 warmups and 300 timed calls
per batch (1/8/64); Core ML exports support batch 1 only and are not silently looped
to mimic larger batches. Outputs are materialized to NumPy after synchronization.
Throughput equals batch/mean-call-time, not an asynchronous launch rate.
Normalization+inference is timed separately. Closed-loop simulation-step time is
reported separately from deployed inference. Teacher action discrepancy is measured
at the same states visited by the deployed policy, outside its inference timer.

Cold process timing includes imports from the early worker timer through first output;
parent launch-to-exit includes interpreter/exit overhead. Load and first-action times
are separate. Input fixture loading is included in process-to-first-action. File and
compiler caches are not flushed, so these are process-cold, not machine-cold tests.
CPU intra-op one thread; PyTorch inter-op retains its default, with no parallel
branches in these serial MLPs. ONNX sequential CPU provider uses one intra/inter-op
thread. Core ML and Metal scheduling are opaque. Background OS load and temperature
were not controlled; repeat medians/std and raw P95/P99 reveal some variability.
Model compilation/export occurs outside steady-state inference timing.

Serialized bytes include model files and required normalization metadata. Logical
weight/initializer bytes are different from total process RSS. The CSV separates
encoded_weight_bytes and known retained tensor payloads from opaque runtime residency.
Core ML weight-blob bytes and ONNX initializer bytes are measured from actual artifacts;
physical per-model residency is not exposed. Storage-only unpacking's resident weights
are counted as FP32, and integer Torch correction buffers are included. Process RSS includes
runtime libraries, allocator caches and shared pages; deltas can be noisy and should
not be interpreted as exact per-model physical memory. MLX active/peak allocations
are recorded when available. No energy mechanism was used.

Development seeds: 11,000,000–11,000,019. Final artifacts are hashed before one
held-out evaluation on 12,000,000–12,000,099. No tuning on held-out outcomes.
Only teacher/training seed 0 is used; these are deployment parity comparisons,
not training-seed generalization estimates. Repeated control groups reuse episode
seeds; total episode count is not a count of independent tasks. Task comparisons across source checkpoints
also reflect different learning recipes and budgets. Focus on a backend versus the
same checkpoint's source reference when assessing preserved task performance.

## Reproduction and artifacts

```sh
uv sync --locked --group deployment
.venv/bin/python scripts/benchmark_deployment.py --plan configs/deployment/m5.json --stage all
.venv/bin/python scripts/benchmark_deployment.py --plan configs/deployment/ort4.json --stage all
.venv/bin/python scripts/report_deployment.py
QUANTRL_DEPLOYMENT_METAL_TESTS=1 .venv/bin/pytest -q -rs
.venv/bin/ruff check .
.venv/bin/mypy
```

Prepare is forbidden once held-out manifests exist. For a complete rerun, copy plans
and choose new artifact/results directories; for resume, run stages individually
and existing worker results are reused. Export a single actor with
`python scripts/export_actor.py CHECKPOINT --backend BACKEND --output DIRECTORY`.
All deployed weights/models are under runs/deployment_m5 and runs/deployment_ort4,
intentionally gitignored. Raw measurements and reports are tracked; back up exported
model files separately. No original checkpoint was modified. No paid compute,
physical SO-101/SO-102 deployment, push to main or release publication was performed.

## Sources

{sources}
"""
    (out / "REPORT.md").write_text(report)
    plots = "".join(
        f"<figure><h2>{name.replace('_', ' ').title()}</h2>{svg}<figcaption>Source: measured Apple M5 runs; units and source checkpoint appear on axes/panels. Storage bits do not imply arithmetic bits.</figcaption></figure>"
        for name, svg in figures
    )
    data = json.dumps(serialized, allow_nan=False).replace("</", "<\\/")
    document = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Apple M5 policy deployment benchmarks</title><style>
body{font:15px/1.55 system-ui,sans-serif;background:#fafaf8;color:#26313c;margin:0}
main{max-width:1280px;margin:auto;padding:32px 24px}h1{font-size:29px;line-height:1.2}
h2{font-size:20px}figure{margin:32px 0;border-top:1px solid #dadfdf;padding-top:16px}
svg{width:100%;height:auto}figcaption{font-size:12px;color:#58636a}label{margin-right:18px}
select{font:inherit;padding:5px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:8px;border-bottom:1px solid #d9dfdf;text-align:left}th{background:#eef1ef}
pre{white-space:pre-wrap;font:13px/1.65 ui-monospace,monospace}.note{color:#76591c}
</style><main><p class="note">MEASURED HARDWARE RESULTS · STORAGE AND EXECUTION PRECISION ARE SEPARATE</p>
<h1>Low-bit policies on Apple M5: what actually helps?</h1>
<p>No retraining. Compare runtime families and same-runtime FP32 controls. Packed weights,
integer execution, and runtime graph optimizations are distinct effects. GPU host overhead
can dominate a single-robot policy call. Full method and limitations appear below.</p>"""
        + plots
        + """
<h2>Inspect actual measurements</h2><label>Checkpoint <select id="case"><option value="all">All</option></select></label>
<label>Runtime <select id="family"><option value="all">All</option></select></label>
<label>Batch <select id="batch"><option>1</option><option>8</option><option>64</option></select></label>
<div class="scroll"><table><thead><tr><th>Checkpoint</th><th>Runtime</th><th>Source / stored bits</th>
<th>Median µs</th><th>P95 µs</th><th>P99 µs</th><th>Actions/s</th><th>vs own FP32</th>
<th>File KiB</th><th>RSS MiB</th><th>Max action error</th><th>Held-out success</th></tr></thead><tbody id="rows"></tbody></table></div>
<details><summary>Full execution semantics, protocol, limitations and reproduction</summary><pre>"""
        + html.escape(report)
        + """</pre></details></main><script>const data="""
        + data
        + """;
for(const [id,key] of [['case','case'],['family','family']])for(const value of new Set(data.map(r=>r[key]))){const o=document.createElement('option');o.value=o.textContent=value;document.getElementById(id).appendChild(o)}
function render(){const c=document.getElementById('case').value,f=document.getElementById('family').value,b=document.getElementById('batch').value;
const body=document.getElementById('rows');body.replaceChildren();
for(const r of data.filter(r=>(c==='all'||r.case===c)&&(f==='all'||r.family===f)&&String(r.batch_size)===b)){
const tr=document.createElement('tr');tr.title=r.arithmetic+' | '+r.dequantization+' | '+r.group;
const values=[r.case,r.backend,r.source_weight_bits+' / '+r.weight_storage_bits,r.median_us.toFixed(2),r.p95_us.toFixed(2),r.p99_us.toFixed(2),Math.round(r.throughput_actions_per_second),r.speedup_vs_same_runtime_fp32===null?'—':r.speedup_vs_same_runtime_fp32.toFixed(2)+'x',(r.serialized_bytes/1024).toFixed(1),(r.rss_after_load_median_bytes/1048576).toFixed(1),r.max_action_error.toExponential(2),r.success_rate===undefined||r.success_rate===null?'pending':(100*r.success_rate).toFixed(1)+'%'];
for(const v of values){const td=document.createElement('td');td.textContent=v;tr.appendChild(td)}body.appendChild(tr)}}
for(const id of ['case','family','batch'])document.getElementById(id).addEventListener('change',render);render();</script></html>"""
    )
    (out / "REPORT.html").write_text(document)
    augment_analysis(out)
    print(
        f"Reported {len(exports)} exports, {len(rows)} benchmark aggregates, {heldout_count} held-out episodes"
    )


if __name__ == "__main__":
    main()
