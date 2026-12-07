#!/usr/bin/env python3
"""Regenerate Markdown, standalone HTML, CSV summaries, and vector research figures."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantrl.distillation_experiment import atomic_json
from quantrl.eval.stats import bootstrap_confidence_interval

METHODS = ["ptq", "qat_adaptive", "kd", "kd_rl"]
LABELS = {
    "ptq": "PTQ",
    "qat_adaptive": "QAT continuation (adaptive)",
    "kd": "KD",
    "kd_rl": "KD + RL",
    "qat_matched": "QAT continuation (frozen ranges)",
    "qat_scratch_historical": "Legacy signed QAT scratch (historical budget)",
    "qat_finetune_historical": "Legacy signed QAT fine-tune (historical budget)",
    "qat_scratch_v2": "QAT scratch (unsigned; historical budget)",
    "qat_finetune_v2": "QAT fine-tune (unsigned; historical budget)",
    "fp32": "FP32",
}
COLORS = ["#62696e", "#c9822c", "#347c86", "#242e52"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/distillation_v1")
    args = parser.parse_args()
    root = Path(args.results)
    rows = json.loads((root / "results.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    heldout = rows[0]["evaluation_split"] == "heldout"
    split_label = "held-out" if heldout else "development"
    frame = pd.DataFrame([{k: v for k, v in r.items() if k != "outcomes"} for r in rows])
    # Conditional binomial score intervals stay informative for all-success policies.
    n, p, z = frame.episodes, frame.success_rate, 1.959963984540054
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    frame["success_wilson_low"] = (center - radius).clip(0, 1)
    frame["success_wilson_high"] = (center + radius).clip(0, 1)
    frame.to_csv(root / "per_seed.csv", index=False)
    # Episode seed and training seed must be distinct columns.
    episodes = pd.DataFrame(
        [
            {
                "task": r["task"],
                "training_seed": r["seed"],
                "bits": r["bits"],
                "method": r["method"],
                **outcome,
            }
            for r in rows
            for outcome in r["outcomes"]
        ]
    )
    episodes.to_csv(root / "episodes.csv", index=False)
    metrics = [
        "success_rate",
        "mean_return",
        "mean_final_distance",
        "validation_action_mse",
        "validation_gaussian_kl",
    ]
    summaries = []
    for (task, bits, method), group in frame.groupby(["task", "bits", "method"]):
        row = {"task": task, "bits": int(str(bits)), "method": method, "n_seeds": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy()
            low, high = bootstrap_confidence_interval(values, resamples=10000)
            row.update(
                {
                    metric: float(values.mean()),
                    metric + "_std": float(values.std(ddof=1)) if len(values) > 1 else None,
                    metric + "_seed_bootstrap_low": low,
                    metric + "_seed_bootstrap_high": high,
                }
            )
        summaries.append(row)
    atomic_json(root / "summary.json", summaries)
    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "summary.csv", index=False)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figures = []

    def save(fig, name):
        fig.savefig(root / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(root / f"{name}.svg", bbox_inches="tight")
        figures.append(
            (name, (root / f"{name}.svg").read_text().split("</svg>")[0].split("<svg", 1)[1])
        )
        plt.close(fig)

    for metric, ylabel, name in (
        ("success_rate", "Final-step success rate", "precision_success"),
        ("mean_return", "Mean episodic return (reward units)", "precision_return"),
        ("mean_final_distance", "Final goal distance (m)", "precision_distance"),
        ("validation_action_mse", "Teacher–student action MSE", "precision_action_mse"),
    ):
        fig, axes = plt.subplots(1, len(plan["tasks"]), figsize=(10, 3.8), squeeze=False)
        for ax, (task, widths) in zip(axes[0], plan["tasks"].items(), strict=True):
            for method, color in zip(METHODS, COLORS, strict=True):
                selected = summary[(summary.task == task) & (summary.method == method)]
                ax.plot(selected.bits, selected[metric], "o-", color=color, label=LABELS[method])
                points = frame[(frame.task == task) & (frame.method == method)]
                for seed, group in points.groupby("seed"):
                    ax.scatter(
                        group.bits + (int(seed) - 1) * 0.035,
                        group[metric],
                        s=15,
                        color=color,
                        alpha=0.45,
                    )
            if metric == "success_rate":
                reference = frame[
                    (frame.task == task) & (frame.method == "fp32")
                ].success_rate.mean()
                ax.axhline(reference, color="black", ls=":", lw=1, label="FP32 teacher")
                ax.set_ylim(-0.03, 1.05)
            ax.set(
                title=f"Fetch{task.title()} · {split_label} episodes",
                xlabel="Weight/activation bits",
                ylabel=ylabel,
                xticks=widths,
            )
            ax.grid(alpha=0.18)
        axes[0, -1].legend(fontsize=8, loc="best")
        fig.suptitle(
            f"{ylabel}: fixed-budget pilot; dots show individual training seeds", fontsize=11
        )
        fig.tight_layout()
        save(fig, name)

    fig, axes = plt.subplots(1, len(plan["tasks"]), figsize=(10, 4.5), squeeze=False)
    context_methods = (
        ["qat_scratch_v2", "qat_finetune_v2"]
        if "qat_scratch_v2" in set(frame.method)
        else ["qat_scratch_historical", "qat_finetune_historical"]
    )
    for ax, (task, widths) in zip(axes[0], plan["tasks"].items(), strict=True):
        for index, method in enumerate([*METHODS, *context_methods]):
            selected = summary[(summary.task == task) & (summary.method == method)]
            ax.plot(
                selected.bits,
                selected.success_rate,
                "o-" if index < 4 else "s--",
                color=COLORS[index] if index < 4 else ("#888888" if index == 4 else "#222222"),
                label=LABELS[method],
            )
        ax.set(
            title=f"Fetch{task.title()} · {split_label} episodes",
            xlabel="Weight/activation bits",
            ylabel="Mean final-step success rate",
            xticks=widths,
            ylim=(-0.03, 1.05),
        )
        ax.grid(alpha=0.18)
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(
        "Historical QAT context · dashed lines have different training budgets", fontsize=11
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.98))
    save(fig, "historical_context")

    fig, axes = plt.subplots(1, len(plan["tasks"]), figsize=(10, 3.8), squeeze=False)
    curves = []
    for task, widths in plan["tasks"].items():
        for seed in plan["seeds"]:
            for bits in widths:
                for method in ("qat_adaptive", "kd_rl"):
                    path = (
                        Path(plan["output_dir"])
                        / f"{task}_seed{seed}"
                        / f"w{bits}"
                        / f"{method}_seed{seed}"
                        / "progress.csv"
                    )
                    if path.exists():
                        progress = pd.read_csv(path)
                        for _, r in progress.iterrows():
                            curves.append(
                                {
                                    "task": task,
                                    "seed": seed,
                                    "bits": bits,
                                    "method": method,
                                    "step": int(r.step),
                                    "success_rate": r.eval_success_rate,
                                }
                            )
    curve = pd.DataFrame(curves)
    curve.to_csv(root / "learning_curves.csv", index=False)
    for ax, (task, widths) in zip(axes[0], plan["tasks"].items(), strict=True):
        for index, bits in enumerate(widths):
            for method, style in (("qat_adaptive", "--"), ("kd_rl", "-")):
                if curve.empty:
                    continue
                selected = curve[
                    (curve.task == task) & (curve.bits == bits) & (curve.method == method)
                ]
                mean = selected.groupby("step").success_rate.mean()
                ax.plot(
                    mean.index,
                    mean.values,
                    style,
                    marker="o",
                    color=COLORS[2 + index % 2],
                    label=f"{bits} bit {LABELS[method]}",
                )
        ax.set(
            title=f"Fetch{task.title()}",
            xlabel="Additional online environment transitions",
            ylabel="Mean development success rate",
            ylim=(-0.03, 1.05),
        )
        ax.grid(alpha=0.18)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Online sample efficiency · BC cost is additional to the x-axis budget", fontsize=11
    )
    fig.tight_layout()
    save(fig, "learning_curves")

    comparisons = []
    paragraphs = []
    for task, widths in plan["tasks"].items():
        for bits in widths:
            selected = frame[(frame.task == task) & (frame.bits == bits)]
            means = selected.groupby("method").success_rate.mean()
            method_text = "; ".join(f"{LABELS[m]} {means[m]:.1%}" for m in METHODS if m in means)
            paragraphs.append(f"- Fetch{task.title()}, {bits} bits: {method_text}.")
            pivot = selected.pivot(index="seed", columns="method", values="success_rate")
            for first, second in (("kd", "ptq"), ("kd_rl", "kd"), ("kd_rl", "qat_adaptive")):
                if first in pivot and second in pivot:
                    differences = (pivot[first] - pivot[second]).dropna()
                    low, high = bootstrap_confidence_interval(differences.to_numpy())
                    comparisons.append(
                        {
                            "task": task,
                            "bits": bits,
                            "contrast": f"{first} - {second}",
                            "seed_differences": differences.to_dict(),
                            "mean_difference": differences.mean(),
                            "seed_bootstrap_low": low,
                            "seed_bootstrap_high": high,
                        }
                    )
    atomic_json(root / "paired_comparisons.json", comparisons)
    ablation_text = ""
    ablation_path = Path("results/distillation_kl_ablation/results.json")
    if ablation_path.exists():
        ablation_rows = json.loads(ablation_path.read_text())
        diagnostic = []
        for task in ("reach", "push"):
            chosen = {
                r["method"]: r
                for r in ablation_rows
                if r["task"] == task and r["method"] in ("kd", "kd_rl")
            }
            if len(chosen) == 2:
                diagnostic.append(
                    f"- Fetch{task.title()} seed 0, {chosen['kd']['bits']} bits: "
                    f"KL-weighted KD {chosen['kd']['success_rate']:.1%}; "
                    f"KL-weighted KD + RL {chosen['kd_rl']['success_rate']:.1%}."
                )
        ablation_text = (
            "## Distribution-matching diagnostic (development only)\n\n"
            + "\n".join(diagnostic)
            + "\n\nKL weight 0.001 changed outcomes, with no consistent recovery across "
            "tasks. Only seed 0 was tested; these checkpoints were excluded from "
            "the frozen primary holdout. Raw KL values and action discrepancies "
            "are retained in the separate ablation results. Action-only BC can "
            "change log standard deviation through shared hidden layers; "
            "whether that causes RL instability remains untested.\n\n"
        )
    resources = json.loads((root / "resources.json").read_text())
    report = f"""# Quantized distillation and SAC + HER: {split_label} results

## Finding

This is a bounded-budget study. Final policy evaluation split: **{split_label}**.
This report contains {len(rows)} policy evaluations and
{sum(r["episodes"] for r in rows):,} episode rollouts, including labeled historical context.
Compare KD + RL with adaptive-range QAT at the same additional online budget.
The data do not justify a general claim that distillation followed by RL
outperforms conventional QAT.

{chr(10).join(paragraphs)}

![Success versus precision](precision_success.png)

![Online development learning curves](learning_curves.png)

These are means over {len(plan["seeds"])} teacher/training seeds, each evaluated on
{plan["eval_episodes"]} identical {split_label} episodes. Full individual results,
returns, final distances, agreement metrics, conditional episode bootstrap intervals,
and failures are in `results.json`, `episodes.csv`, and `per_seed.csv`.
The HTML and per-seed CSV also show 95% Wilson intervals conditional on a policy,
which remain informative when all sampled episodes succeed or fail.
`summary.csv` includes standard deviations and seed bootstrap intervals; with only
three seeds those intervals are descriptive and unstable. All-success bootstrap
intervals do not prove zero failure probability. No significance claim is made.

## Protocol and cost

The protocol was written before experiments in `docs/DISTILLATION_PROTOCOL.md`.
Teacher architectures and normalization are preserved. Per-channel weights,
unsigned post-ReLU activations, FP32 biases/critics, and floating-point fake
quantization match the corrected Phase 4 design. Students start from teacher
weights plus train-only calibration; this is teacher-initialized distillation.
Training inputs come from {plan["collection_episodes"]} complete teacher trajectories
({plan["collection_episodes"] * 50} transitions); validation is on separate trajectories.
BC uses {plan["bc_steps"]} updates, batch {plan["batch_size"]}, LR {plan.get("bc_lr", 1e-4)}.
Online arms use {plan["rl_steps"]} additional transitions and
{plan["updates_per_step"]} SAC/HER updates per transition. Teacher pretraining steps
are retained per result row. Collection, validation and evaluation costs are separate
from additional RL steps; BC compute is additional to QAT continuation.
The learning-curve x axis measures online sample efficiency, not total end-to-end cost.

The primary paired control is `qat_adaptive`. Initial `qat_matched` rows are retained
as a frozen-activation-range ablation: its name predates discovery of the mismatch.
Both main online arms inherit teacher critics, temperature and critic optimizer state,
reset actor Adam, use new replay, and update normalization online. KD's learned
activation ranges differ from PTQ's initial ranges by design. No demonstration replay
is mixed into RL. This is SAC + HER continuation, not residual RL or RLPD.

{ablation_text}## Historical artifact audit

`results/distillation_v1/audit.json` contains the branch history, checksums, configs,
and checkpoint inventory.
86 top-level research checkpoints loaded successfully. A subsequent location audit
found 72 corrected-grid QAT checkpoints under `runs/v2/`; their full inventory
and hashes are recorded in `results/distillation_v1/v2_checkpoint_audit.json`.
All 38 Phase 4 success means
recomputed from saved per-seed rows matched their summary files. The corrected unsigned
sweep reports Reach 4-bit PTQ 88%, QAT fine-tuning 100%, QAT scratch 99%; Push 5-bit
QAT scratch 98.7%. Earlier signed-grid references (approximately 82%, 96%, 96.3%)
belong to different experiments. Reach FP32's original three seeds each have 100
saved evaluation episodes and 100% success. Re-evaluations of existing QAT actors
use the new paired {split_label} seeds, with original training budgets.
Their results are contextual and cannot be called equal-cost comparisons.
The top-level QAT actors omit the grid field and are **legacy signed-grid**
checkpoints; they do not correspond to the corrected unsigned-grid sweep CSVs.
Their re-evaluations are retained with explicit legacy labels. Corrected unsigned
actors under `runs/v2/` were frozen separately and evaluated on the same held-out
seeds after discovering this location mismatch. The primary KD/PTQ/adaptive-QAT
policies and their frozen manifest did not change. The corrected historical QAT
actors still have much larger training budgets, so they are context, not equal-cost
comparisons. All 158 original research checkpoints were preserved. Arithmetic
agreement of CSVs alone does not prove checkpoint correspondence.
Checkpoint hashes establish which artifacts were used; arithmetic verification alone
is not a full rerun of every historical experiment. Existing detector/disturbance work
and original checkpoints were preserved.

## Limitations and negative results

- Low-bit behavioral matching does not ensure closed-loop success; teacher-only
  trajectories omit states induced by a failing student. DAgger is not implemented.
- Some KD + RL runs lose performance relative to KD. Every fixed final checkpoint
  and unfavorable result is retained; no best-of-checkpoint selection was used.
- Development seeds were used for diagnostics; final primary policies were then
  frozen by hash and evaluated once on the new 10-million held-out range. The
  disturbance study's held-out seeds remain untouched. No training followed holdout.
- The primary pilot uses action MSE. Gaussian KL is implemented and measured;
  its nonzero-weight ablation is a separate seed-0 development diagnostic in
  `results/distillation_kl_ablation/`; it cannot establish a general advantage.
- Agreement metrics include all four action outputs; Fetch blocks the gripper,
  so discrepancy in its fourth output does not directly measure control error.
- Teacher critics may be inconsistent with a low-bit student. This experiment
  does not test fresh critics or alternate entropy schedules.
- Three teacher seeds and {plan["eval_episodes"]} rollout episodes per seed limit precision. Short
  RL budgets cannot establish convergence or exclude improvement at larger budgets.
- Historical scratch/fine-tuning runs have different budgets. Total training cost
  includes teacher learning and offline supervision; there is no free initialization.
- CPU was available in the restricted execution context. No CUDA or paid compute was
  used. MPS is supported through shared device utilities but these pilots ran on CPU.
- Fake quantization runs with floating-point tensors. No integer-hardware latency,
  energy, or deployment-memory benefit was measured or claimed.

Training invocation peak process RSS: {resources["peak_rss_bytes"] / 2**20:.1f} MiB.
Generated run artifacts: {resources["artifact_bytes"] / 2**20:.1f} MiB.
Resource accounting is process high-water RSS and artifact bytes, not a whole-machine
memory trace. Invocation time is recorded per invocation and does not aggregate restarts.

## Reproduction

```sh
.venv/bin/python scripts/audit_research_artifacts.py
.venv/bin/python scripts/run_distillation.py --plan configs/distillation/smoke.json
.venv/bin/python scripts/run_distillation.py --plan configs/distillation/pilot.json
.venv/bin/python scripts/evaluate_distillation_holdout.py
.venv/bin/python scripts/evaluate_corrected_qat.py
.venv/bin/python scripts/report_distillation.py --results {root}
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
```

Re-running the same plan validates provenance and resumes partial BC/RL states.
Use new output/results directories for changed plans, budgets, or ablations. Tensor
checkpoints/datasets live under `{plan["output_dir"]}` and are intentionally gitignored;
portable raw results, hashes, plots and this report are tracked. Checkpoints must be
backed up separately before moving machines. The HTML embeds all plots and result
data and has no network dependencies.

## Remaining before V1 release

The fixed-budget primary study has one frozen held-out evaluation; final code review,
merging and release approval remain. Establish any claim about converged performance
with a separately registered longer-budget study and fresh held-out seeds. The KL
ablation is development-only; higher-precision student and critic-initialization
ablations remain necessary for mechanistic claims. Longer training should follow
development evidence, not a broad
blind sweep. Verify portable checkpoint backups and any intended integer deployment
backend independently. No general superiority or V1 release approval is claimed here.
"""
    if not heldout and (root / "heldout/evaluation_cost.json").exists():
        report = "> Final fixed-policy results: [held-out report](heldout/REPORT.md).\n\n" + report
    (root / "REPORT.md").write_text(report)
    if heldout:
        report += "\nHeld-out evaluation used the frozen manifest in `frozen_manifest.json`. "
        report += "No KL diagnostic checkpoint was selected for this evaluation.\n"
        (root / "REPORT.md").write_text(report)
    plots = "".join(
        f"<figure><h2>{name.replace('_', ' ').title()}</h2><svg{svg}</svg>"
        "<figcaption>Source: fixed-budget development pilot. Lines are training-seed means; "
        "faint dots show seeds. No held-out results.</figcaption></figure>"
        for name, svg in figures
    )
    data = json.dumps(frame.fillna("").to_dict("records")).replace("</", "<\\/")
    narrative = html.escape(report)
    document = (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quantized distillation research report</title>
<style>body{font:16px/1.55 system-ui,sans-serif;
color:#26313c;
background:#fafaf8;
margin:0}
main{max-width:1120px;
margin:auto;
padding:36px 24px}h1{font-size:30px;
line-height:1.2}
h2{font-size:20px}p{max-width:850px}.status{color:#71551d;
font-weight:600}
figure{margin:36px 0;
border-top:1px solid #d9dddf;
padding-top:16px}svg{width:100%;
height:auto}
figcaption{font-size:13px;
color:#53606b}label{margin-right:20px}select{font:inherit;
padding:5px}
table{border-collapse:collapse;
width:100%;
font-size:13px}th,td{padding:9px;
text-align:left;

border-bottom:1px solid #d9dddf}th{background:#edf0ef}pre{white-space:pre-wrap;
font:14px/1.65 ui-monospace,monospace}
.scroll{overflow:auto}details{margin:32px 0}a{color:#216c79}</style>
<main>
<p class="status">DEVELOPMENT PILOT · HELD-OUT EVALUATION PENDING</p>
<h1>Can distillation recover low-bit robot control?</h1>
<p>Matched teacher architectures, immutable datasets, and SAC + HER continuation.
The evidence is mixed. This study does not establish a general advantage over QAT.</p>
"""
        + plots
        + """<h2>Inspect precision and training-seed variability</h2>
<p>Every row is one trained policy. Intervals are Wilson score intervals
conditional on that policy;

training-seed uncertainty is separate. Historical QAT budgets differ from the pilot.</p>
<label>Task <select id="task">
<option value="all">All</option>
<option>reach</option>
<option>push</option>
</select>
</label>
<label>Precision <select id="bits">
<option value="all">All</option>
<option>3</option>
<option>4</option>
<option>5</option>
<option>32</option>
</select>
</label>
<div class="scroll">
<table>
<thead>
<tr>
<th>Task</th>
<th>Bits</th>
<th>Seed</th>
<th>Method</th>
<th>Success [95% Wilson CI]</th>
<th>Return</th>
<th>Distance (m)</th>
<th>Action MSE</th>
<th>BC updates</th>
<th>RL steps</th>
</tr>
</thead>
<tbody id="rows">
</tbody>
</table>
</div>
<details>
<summary>Full protocol, limitations, audit, and reproduction commands</summary>
<pre>"""
        + narrative
        + """</pre>
</details>
</main>
<script>const data="""
        + data
        + "; const labels="
        + json.dumps(LABELS)
        + """;

function render(){const task=document.getElementById('task').value;
const bits=document.getElementById('bits').value;

const body=document.getElementById('rows');
body.replaceChildren();

for(const r of data.filter(r=>(task==='all'||r.task===task)&&(bits==='all'||
String(r.bits)===bits))){
const tr=document.createElement('tr');
const values=[
r.task,r.bits,r.seed,labels[r.method]||r.method,
(r.success_rate*100).toFixed(1)+'% ['+
(r.success_wilson_low*100).toFixed(1)+', '+(r.success_wilson_high*100).toFixed(1)+']',
r.mean_return.toFixed(2),
r.mean_final_distance.toFixed(4),
r.validation_action_mse.toExponential(2),r.bc_updates,r.rl_steps];

for(const value of values){const td=document.createElement('td');
td.textContent=value;
tr.appendChild(td)}body.appendChild(tr)}}
for(const id of ['task','bits'])document.getElementById(id).addEventListener('change',render);
render();

</script></html>"""
    )
    if not heldout and (root / "heldout/evaluation_cost.json").exists():
        document = document.replace(
            "DEVELOPMENT PILOT · HELD-OUT EVALUATION PENDING",
            "DEVELOPMENT RESULTS · FINAL HELD-OUT EVALUATION AVAILABLE",
        )
        document = document.replace(
            "<h1>Can distillation recover low-bit robot control?</h1>",
            "<h1>Can distillation recover low-bit robot control?</h1>"
            '<p><a href="heldout/REPORT.html">Open final held-out report</a></p>',
        )
    if heldout:
        document = document.replace(
            "DEVELOPMENT PILOT · HELD-OUT EVALUATION PENDING",
            "FIXED-BUDGET STUDY · FROZEN HELD-OUT EVALUATION",
        )
        document = document.replace(
            "Source: fixed-budget development pilot.",
            "Source: fixed-budget study; final comparisons use held-out episodes.",
        )
        document = document.replace(
            "No held-out results.", "Learning curves use development episodes only."
        )
    (root / "REPORT.html").write_text(document)
    print(f"Wrote reports, {len(figures)} PNG/SVG figures, and summaries to {root}")


if __name__ == "__main__":
    main()
