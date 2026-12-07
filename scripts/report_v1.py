#!/usr/bin/env python3
"""Build the consolidated V1 report from independently checked saved artifacts."""

# ruff: noqa: E501 -- Embedded report prose and standalone HTML/JS.
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("results/v1_release")
COLORS = ["#235789", "#c35a25", "#398273", "#775487", "#8b6a25"]
LABEL = {
    "fp32": "FP32",
    "ptq": "PTQ",
    "qat_finetune": "QAT fine-tune",
    "qat_scratch": "QAT scratch",
    "qat_adaptive": "QAT continuation",
    "kd": "KD",
    "kd_rl": "KD + RL",
}


def image_data(path, mime):
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def build():
    audit = json.loads((ROOT / "scientific_audit.json").read_text())
    if audit["status"] != "PASS":
        raise ValueError("Scientific audit must pass before report generation")
    hist = pd.DataFrame(audit["historical_success"])
    kd = pd.DataFrame(audit["distillation_summary"])
    per = pd.read_csv("results/distillation_v1/heldout/per_seed.csv")
    dep = pd.read_csv("results/deployment_report/analysis/precision_comparison.csv")
    bench = pd.read_csv("results/deployment_report/benchmark_summary.csv")
    figures = ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
            "axes.prop_cycle": plt.cycler(color=COLORS),
        }
    )
    figure_list = []

    def save(fig, name, caption):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(figures / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)
        figure_list.append({"file": f"figures/{name}.png", "caption": caption})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task in zip(axes, ["reach", "push"], strict=True):
        for method in ["ptq", "qat_finetune", "qat_scratch"]:
            r = hist[(hist.task == task) & (hist.method == method)].sort_values("bits")
            r = r[r.bits < 32]
            ax.plot(r.bits, 100 * r["mean"], marker="o", label=LABEL[method])
            ax.fill_between(r.bits, 100 * r.ci_low, 100 * r.ci_high, alpha=0.10)
        baseline = hist[(hist.task == task) & (hist.method == "fp32")]["mean"].iloc[0]
        ax.axhline(100 * baseline, color="#52606b", linestyle="--", label="FP32")
        ax.set(
            title="Fetch" + task.title(),
            xlabel="Weight / activation grid bits",
            ylabel="Final success (%)",
            ylim=(0, 105),
            xticks=[2, 3, 4, 5, 6, 8],
        )
        ax.legend(fontsize=8)
    save(
        fig,
        "precision_methods",
        "Corrected unsigned-grid Phase 4: 3 training seeds × 100 evaluation episodes per policy. Bands are descriptive seed-bootstrap intervals, not proof of significance. Fine-tune and scratch training budgets differ; source: phase4_*_sweep*.csv.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task in zip(axes, ["reach", "push"], strict=True):
        for i, method in enumerate(["ptq", "qat_adaptive", "kd", "kd_rl"]):
            r = kd[(kd.task == task) & (kd.method == method)].sort_values("bits")
            x = r.bits.to_numpy() + (i - 1.5) * 0.1
            ax.errorbar(
                x,
                100 * r.success_rate,
                yerr=[
                    100 * (r.success_rate - r.success_rate_seed_bootstrap_low),
                    100 * (r.success_rate_seed_bootstrap_high - r.success_rate),
                ],
                fmt="o-",
                capsize=3,
                label=LABEL[method],
            )
            for bit in r.bits:
                points = per[
                    (per.task == task) & (per.bits == bit) & (per.method == method)
                ].success_rate
                ax.scatter([bit + (i - 1.5) * 0.1] * len(points), 100 * points, s=13, alpha=0.45)
        ax.set(
            title="Fetch" + task.title(),
            xlabel="Weight / activation grid bits",
            ylabel="Held-out final success (%)",
            ylim=(0, 105),
            xticks=sorted(kd[(kd.task == task) & (kd.bits < 32)].bits.unique()),
        )
        ax.legend(fontsize=8)
    save(
        fig,
        "distillation_methods",
        "Fixed-budget comparison: 3 seeds × 100 held-out episodes per point. Dots include individual seeds; whiskers are seed-bootstrap intervals with only three seeds. KD adds offline compute; QAT and KD+RL each add 1,000 online transitions.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task in zip(axes, ["reach", "push"], strict=True):
        for method in ["ptq", "qat_adaptive", "kd", "kd_rl", "qat_scratch_v2", "qat_finetune_v2"]:
            r = per[(per.task == task) & (per.method == method)]
            ax.scatter(
                r.total_training_interactions,
                100 * r.success_rate,
                label=LABEL.get(method, method.replace("_v2", "").replace("_", " ")),
                s=25,
                alpha=0.65,
            )
        ax.set(
            title="Fetch" + task.title(),
            xlabel="Training + teacher collection interactions",
            ylabel="Held-out success (%)",
            ylim=(0, 105),
        )
        ax.legend(fontsize=7)
    save(
        fig,
        "training_budget",
        "Each dot is a frozen policy; x includes teacher pretraining and training collection as recorded, excludes validation and offline BC compute. Different bits/methods/budgets are not a controlled causal budget experiment. Source: heldout/per_seed.csv.",
    )
    curves = pd.read_csv("results/distillation_v1/heldout/learning_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task in zip(axes, ["reach", "push"], strict=True):
        for (curve_bits, curve_method), r in curves[curves.task == task].groupby(
            ["bits", "method"]
        ):
            mean = r.groupby("step").success_rate.mean()
            ax.plot(
                mean.index,
                100 * mean,
                label=f"{curve_bits}b {LABEL.get(str(curve_method), str(curve_method))}",
            )
        ax.set(
            title="Fetch" + task.title(),
            xlabel="Additional online transitions",
            ylabel="Development success (%)",
            ylim=(0, 105),
        )
        ax.legend(fontsize=7)
    save(
        fig,
        "learning_curves",
        "Means across available training seeds; development trajectories, not held-out scores or convergence guarantees. Existing fixed-budget online logs; teacher pretraining and BC costs are excluded from this x axis.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task in zip(axes, ["reach", "push"], strict=True):
        for method in ["ptq", "qat_adaptive", "kd", "kd_rl"]:
            r = kd[(kd.task == task) & (kd.method == method)].sort_values("bits")
            ax.plot(r.bits, r.validation_action_mse, "o-", label=LABEL[method])
        ax.set(
            title="Fetch" + task.title(),
            xlabel="Weight / activation grid bits",
            ylabel="Validation deterministic action MSE",
            ylim=(0, None),
        )
        ax.legend(fontsize=8)
    save(
        fig,
        "action_discrepancy",
        "Policy-specific observation normalization is applied to the same validation raw states/goals; 3-seed mean. This validation discrepancy is distinct from closed-loop success and deployed-trajectory action MSE.",
    )
    controls = dep[
        (dep.group == "deployment_ort4") & dep.backend.isin(["ort_fp32", "ort_int8", "ort_packed4"])
    ]
    for metric, name, ylabel in [
        ("serialized_bytes", "serialized_footprint", "Serialized deployment package (KiB)"),
        ("median_us", "batch1_latency", "Batch-1 synchronized call median (µs)"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, task in zip(axes, ["reach", "push"], strict=True):
            r = (
                controls[controls["case"] == task + "_qat4"]
                .set_index("backend")
                .loc[["ort_fp32", "ort_int8", "ort_packed4"]]
            )
            v = r[metric].to_numpy() / (1024 if metric == "serialized_bytes" else 1)
            ax.bar(["FP32", "INT8", "Packed W4"], v, color=COLORS[:3])
            ax.set(
                title="Fetch" + task.title() + " QAT4 source",
                ylabel=ylabel,
                ylim=(0, max(v) * 1.35),
            )
            for bar_index, y in enumerate(v):
                ax.text(bar_index, y, f"{y:.2f}", ha="center", va="bottom")
            if metric == "median_us":
                repeats = [json.loads(t) for t in r.repeat_medians_us]
                for i, values in enumerate(repeats):
                    ax.scatter([i] * len(values), values, s=20, color="#172d3d")
        save(
            fig,
            name,
            "Supplemental ONNX group only; same source policy and CPU runtime. W4 storage dequantizes to FP32 arithmetic. Package bytes are not resident memory. Latency dots are 3 repeat medians, not confidence intervals; each repeat contains 300 timed calls after warmup.",
        )
    for metric, name, ylabel in [
        ("median_us", "batch_sensitivity", "Median call latency (µs)"),
        ("throughput_actions_per_second", "throughput", "Throughput (actions / second)"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, task in zip(axes, ["reach", "push"], strict=True):
            for backend in ["ort_fp32", "ort_int8", "ort_packed4"]:
                r = bench[
                    (bench.group == "deployment_ort4")
                    & (bench["case"] == task + "_qat4")
                    & (bench.backend == backend)
                ].sort_values("batch_size")
                ax.plot(r.batch_size, r[metric], "o-", label=backend)
            ax.set(
                title="Fetch" + task.title() + " QAT4 source",
                xlabel="Batch size (log scale)",
                ylabel=ylabel,
                xscale="log",
                xticks=[1, 8, 64],
            )
            ax.set_xticklabels(["1", "8", "64"])
            ax.set_ylim(bottom=0)
            ax.legend(fontsize=8)
        save(
            fig,
            name,
            "Supplemental ONNX group; 900 calls per configuration pooled from 3 repeats. Throughput is batch / mean latency, not inverse median. Batch-size plot is not evidence of batched closed-loop task performance.",
        )
    fig, ax = plt.subplots(figsize=(7, 5))
    for export_backend, r in dep.groupby("backend"):
        ax.scatter(
            100 * r.reference_success_rate,
            100 * r.success_rate,
            s=30,
            alpha=0.6,
            label=str(export_backend),
        )
    ax.plot([0, 100], [0, 100], "--", color="#52606b")
    ax.set(
        xlabel="Source reference held-out success (%)",
        ylabel="Export held-out success (%)",
        xlim=(0, 103),
        ylim=(0, 103),
    )
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    save(
        fig,
        "export_task_parity",
        "All 69 export/control rows, each 100 matched held-out episodes; duplicate timing-group controls remain visible. Points below the diagonal lose success. Core ML W4 Push is 87% versus 100%; task parity does not imply action parity.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, task in zip(axes, ["reach", "push"], strict=True):
        selected = dep[(dep["case"] == task + "_fp32") & (dep.backend != "torch_reference")]
        for index, bits_value in enumerate([32, 16, 4]):
            subset = selected[selected.stored_weight_bits == bits_value]
            ax.scatter(
                subset.serialized_bytes / 1024,
                100 * subset.success_rate,
                label=f"W{bits_value} stored",
                s=55,
                color=COLORS[index],
            )
        ax.set(
            title="Fetch" + task.title() + " FP32 source",
            xlabel="Serialized package (KiB)",
            ylabel="Held-out success (%)",
            ylim=(0, 105),
            xlim=(0, None),
        )
        if task == "push":
            row = selected[selected.backend == "coreml_w4"].iloc[0]
            ax.annotate(
                "Core ML W4: 87%",
                (row.serialized_bytes / 1024, 100 * row.success_rate),
                xytext=(110, 70),
                arrowprops={"arrowstyle": "->"},
            )
        ax.legend(fontsize=8)
    save(
        fig,
        "storage_task_tradeoff",
        "FP32 source checkpoints only; 100 paired held-out episodes per export. Color denotes serialized weight bits, not arithmetic. Backend-specific files and metadata differ. Core ML W4 is separately labeled new PTQ; full exact byte/latency/parity tables retain all sources and runtimes.",
    )
    historical_table = hist[
        ["task", "method", "bits", "n_seeds", "mean", "ci_low", "ci_high"]
    ].to_dict(orient="records")
    methods = kd[kd.method.isin(["ptq", "qat_adaptive", "kd", "kd_rl"])][
        [
            "task",
            "bits",
            "method",
            "n_seeds",
            "success_rate",
            "success_rate_seed_bootstrap_low",
            "success_rate_seed_bootstrap_high",
        ]
    ].to_dict(orient="records")
    machine = {
        "structure": audit["structure"],
        "historical": historical_table,
        "distillation": methods,
        "deployment": dep.astype(object).where(pd.notna(dep), None).to_dict(orient="records"),
        "figures": figure_list,
    }
    (ROOT / "results_summary.json").write_text(
        json.dumps(machine, indent=2, allow_nan=False) + "\n"
    )

    def score(task, bits, method):
        return 100 * float(
            kd[(kd.task == task) & (kd.bits == bits) & (kd.method == method)].success_rate.iloc[0]
        )

    core = dep[(dep["case"] == "push_fp32") & (dep.backend == "coreml_w4")].iloc[0]

    def hist_score(task, bits, method):
        return 100 * float(
            hist[(hist.task == task) & (hist.bits == bits) & (hist.method == method)]["mean"].iloc[
                0
            ]
        )

    sections = [
        (
            "Abstract",
            f"""This empirical study asks how numerical precision, training method and deployment execution affect SAC/HER robotic policies in FetchReach and FetchPush. Corrected-grid QAT can recover performance lost under PTQ, with task-dependent limits: Reach W4A4 fine-tuning reaches {hist_score("reach", 4, "qat_finetune"):.1f}% versus PTQ {hist_score("reach", 4, "ptq"):.1f}%; Push W5A5 scratch reaches {hist_score("push", 5, "qat_scratch"):.1f}% versus PTQ {hist_score("push", 5, "ptq"):.1f}% under different training budgets. Teacher-initialized distillation and bounded SAC/HER continuation yield mixed results and do not consistently outperform QAT. Actual low-bit exports reduce serialized storage but provide no dependable batch-1 acceleration over optimized ONNX FP32 on Apple M5. ONNX packed W4 dequantizes for FP32 computation. Core ML W4 Push falls from {100 * core.reference_success_rate:.0f}% to {100 * core.success_rate:.0f}% success. These are engineering and empirical findings, not a new state-of-the-art algorithm or physical deployment.""",
        ),
        (
            "Motivation and research questions",
            """Efficient single-robot control needs predictable next-action delay and preserved closed-loop behavior, not only smaller weight files. This project tests ten questions: the precision threshold of learned policies; QAT recovery over PTQ; fine-tune versus scratch; KD versus QAT; RL recovery after KD; Reach versus Push sensitivity; serialized storage reduction; actual acceleration; exported-policy task preservation; and limits of small MLP quantization on consumer hardware. Disturbance and detector studies remain available as supporting historical work; they are not evidence for low-bit acceleration.""",
        ),
        (
            "SAC, HER and actor semantics",
            """SAC trains a stochastic squashed-Gaussian actor with twin critics and an entropy objective. HER relabels replay goals using future achieved goals for sparse-reward learning. Evaluation uses deterministic tanh(mean), not stochastic samples. Reach exports have 13→256→256→4 dimensions; Push 28→256→256→256→4. Unused log-standard-deviation head rows are removed in deployment. Original NumPy float64 observation/goal normalization, raw and normalized clipping, followed by float32 actor input are retained. Actions remain in [-1,1]^4; the Fetch environments ignore the gripper component. Critics remain FP32 in the studied actor quantization. Source: src/quantrl/{algos,envs,checkpoint.py,training.py}.""",
        ),
        (
            "Quantization and training methods",
            """PTQ freezes an existing actor and calibrates quantizer ranges on separate teacher data. QAT fine-tuning continues a pretrained actor with quantization in the forward pass; scratch trains with quantization from initialization. Symmetric per-output-channel weight grids and unsigned post-ReLU activation grids characterize corrected runs/v2; older signed-grid checkpoints remain labeled historical. Biases and floating-point reference computation stay FP32. Fake quantization uses floating-point round/clip/scale operations with surrogate gradients and demonstrates numerical robustness, not integer hardware speed.

KD uses the same architecture, initialized from the teacher, with deterministic action MSE on teacher trajectories (not a smaller student architecture). Train and validation each contain 20 teacher episodes / 1,000 transitions per task/training seed. BC uses 500 updates of batch 256 at LR 1e-4. The primary KL coefficient is zero; optional KL diagnostics/ablation are retained without a superiority claim. KD+RL adds 1,000 SAC/HER transitions at 0.2 updates/transition. Adaptive-range QAT continuation is the main matched-online-budget control. BC compute and teacher pretraining make this unequal total compute; collection, validation and online transitions are reported separately.""",
        ),
        (
            "Experimental protocol and independence",
            f"""The saved distillation study contains {audit["structure"]["distillation_policy_evaluations"]} policy evaluations / {audit["structure"]["distillation_rollouts"]:,} held-out rollouts, across three teacher/training seeds. Each policy has 100 episodes at seeds 10,000,000–10,000,099; the same seeds are reused across policies and training seeds. There are {audit["structure"]["distillation_unique_task_seed_pairs"]} distinct task/seed identities, not 10,200 independent scenarios. This includes 7,800 initial rollouts and 2,400 corrected-QAT context rollouts. Deployment adds {audit["structure"]["deployment_rollouts"]:,} B1 rollouts at seeds 12,000,000–12,000,099 using training seed 0, with {audit["structure"]["deployment_unique_task_seed_pairs"]} task/seed identities. The combined 17,100 rollouts span {audit["structure"]["combined_unique_task_seed_pairs"]} task/seed identifiers, not a single pooled independent sample.

Teacher collection, validation and development seed offsets are 7M, 8M and 9M; deployment development starts at 11M. Numeric seed separation and frozen hashes pass audit. They do not prove perfect distributional independence or eliminate all researcher choices. Historical Phase 4 episodes use different evaluation conditions and budgets and must not be pooled as paired held-out controls. Source revisions marked dirty in historical metadata prevent reconstruction from that commit hash alone; frozen artifacts, configurations and current compatible code are required.""",
        ),
        (
            "Precision limits and QAT recovery",
            f"""Corrected Phase 4 means over three seeds: Reach W4A4 PTQ {hist_score("reach", 4, "ptq"):.1f}%, fine-tune {hist_score("reach", 4, "qat_finetune"):.1f}% and scratch {hist_score("reach", 4, "qat_scratch"):.1f}%. Push W4A4 PTQ {hist_score("push", 4, "ptq"):.1f}%, fine-tune {hist_score("push", 4, "qat_finetune"):.1f}% and scratch {hist_score("push", 4, "qat_scratch"):.1f}%; at W5A5, Push scratch reaches {hist_score("push", 5, "qat_scratch"):.1f}%. Below these widths the method/task trade-off worsens rather than following a universal bit threshold. The complete precision tables and individual seeds are retained, including unfavorable cases. Reach baseline training is 30,000 transitions and Push 1,000,000; fine-tune and scratch budgets differ, so these curves do not isolate training method at equal total cost.""",
        ),
        (
            "Distillation and RL post-training",
            "\n\n".join(
                f"Fetch{task.title()} W{bits}A{bits}: "
                + "; ".join(
                    f"{LABEL[m]} {score(task, bits, m):.1f}%"
                    for m in ["ptq", "qat_adaptive", "kd", "kd_rl"]
                )
                + "."
                for task, bits in [("reach", 3), ("reach", 4), ("push", 4), ("push", 5)]
            )
            + """\n\nKD+RL helps selected settings and harms others. Reach 3-bit deterioration is a substantive negative finding. A 1,000-transition continuation does not establish eventual convergence limits; it does establish that the tested recipe is not uniformly superior. Teacher/student validation action discrepancy and task success are different metrics. Lower imitation MSE is not guaranteed to improve nonlinear closed-loop control.""",
        ),
        (
            "Statistics and comparison limits",
            """Plot points show seed means or individual seed outcomes as captioned. Episode Wilson intervals condition on one frozen policy; they do not include training uncertainty. Saved bootstrap intervals over three training seeds are descriptive and unstable. Degenerate all-success bootstrap intervals do not prove zero failure probability. Paired seed differences preserve common-seed structure but do not make the whole campaign independent. The audit recalculates saved means, standard deviations, Wilson intervals, seed-bootstrap intervals and paired contrasts. No causal or statistical significance claim is inferred from three timing repetitions or three training seeds.""",
        ),
        (
            "Exactly which precision executes",
            """Weight storage precision, activation operand precision, dot-product arithmetic and accumulation are distinct. PyTorch/ONNX integer exports preserve trained ≤8-bit grids in INT8 containers; dot products accumulate INT32, then scaling/bias/nonlinear operations use FP32 (Torch unsigned-8 offset correction also uses an INT64 buffer). A four-bit grid in an eight-bit container executes INT8, not INT4 arithmetic.

ONNX packed W4 accuracy_level=0 uses FP32 activations and execution-time unpack/dequantization. Matching ORT 1.32.0 source and saved local stack samples identify FP32 FMA at batch 1 and tiled dequantization followed by FP32 SGEMM at batch 64. MLX consumes packed W4 with FP32 activations; its ISA was not verified. The storage-only packed control expands to FP32 on load. ORT FP16 profiles show FP32 FusedGemm plus casts; half-sized files do not prove FP16 arithmetic. Core ML CPU_ONLY W4 is new weight-only PTQ with floating-point computation and does not transfer the original QAT scheme. Internal promotions/accumulation can remain opaque.""",
        ),
        (
            "Hardware benchmarks and storage",
            """Apple M5 arm64, macOS 26.5, 16 GiB unified memory. The 168,300 steady timed calls use 100 warmups, 3 randomized process repetitions × 300 calls at batches 1/8/64 (Core ML B1 only). ONNX intra/inter-op threads are one; PyTorch intra-op is one, inter-op default; GPU/Core ML scheduling is runtime-controlled. Synchronized NumPy-to-NumPy boundaries include dispatch and relevant transfers. Cold imports/load/first action and normalization+inference are separate from warm inference; MuJoCo simulation is separately measured. Compiler/file caches are not forcibly cleared and thermal/OS equivalence is not proven.

ONNX INT8 package reductions are 3.59–3.69×; packed W4 5.24–5.73× versus slim same-source/same-runtime FP32. Package bytes include required model/weight files and descriptors; encoded weights are separately recorded. Resident tensor estimates omit opaque allocator/prepacking buffers; RSS includes libraries/caches/shared pages. No system-memory reduction or energy saving is established by these storage ratios.""",
        ),
        (
            "Latency findings and mechanism evidence",
            """The primary QAT4 Reach/Push FP32 medians are 8.209/10.875 µs versus INT8 8.791/11.5205 µs; supplemental controls reverse ordering: FP32 9.167/11.542 µs versus INT8 8.292/11.042 µs. Thus no dependable B1 low-bit win is demonstrated. Supplemental packed W4 takes 12.417/19.833 µs. B8 INT8 helps by about 1.13–1.28× over its same-group FP32 control, but at B64 it loses the advantage. Throughput is batch divided by mean latency, not reciprocal median.

Measured graph evidence: Reach QAT4 FP32/INT8/W4 executes 15/27/18 CPU nodes; Push 20/36/24. INT8 adds casts, scaling and explicit elementwise work while FP32 fuses GEMM/bias/activation. INT4 execution-time dequantization is established. Tiny input/output dimensions and fixed runtime overhead plausibly reduce arithmetic benefits. Cache residency and bandwidth bottlenecks were not measured. First-call profiler durations and statistical stack samples cannot allocate percentages of steady latency to these causes. These conclusions are specific to small MLPs and the tested host boundary, not large models or fully device-resident multi-robot workloads.""",
        ),
        (
            "Closed-loop exports and prominent regression",
            f"""Faithful integer/packed exports generally track their own source checkpoints: Reach QAT4 stays at 100%, Push QAT4 reference and ONNX W4 at 61%; MLX W4 at 62% is a single paired gain, not evidence of better policy quality. Push QAT5 and QAT8 references are 97% and 100%. These source differences are training effects, not pure backend comparisons.

Core ML W4 Push is not a task-preserving replacement: {100 * core.reference_success_rate:.0f}% → {100 * core.success_rate:.0f}% success, 13 paired losses and zero wins. Mean final distance increases from {core.reference_final_distance_m:.5f} to {core.mean_final_distance_m:.5f} m. Its {core.serialized_bytes / 1024:.2f} KiB package is 6.80× smaller, but {core.median_us:.2f} µs B1 median is essentially unchanged from Core ML FP32 33.583 µs and slower than optimized ONNX FP32. Reach W4 retains 100% success despite substantial action error; task success alone does not establish numerical parity. FP16 can cross quantizer thresholds and remains an approximation.""",
        ),
        (
            "Representative demonstrations",
            """Three new fixed demonstrations use the first held-out seed for Reach KD and Push ONNX W4, plus the lowest saved Core ML W4 failure seed. Each comparison uses matched resets. Selection rules, paths and outcomes are in assets/v1/media_manifest.json. The failure clip is intentionally illustrative, not a random sample. Six rendering trajectories are excluded from study counts and statistics. Existing PTQ/QAT videos remain supporting historical demonstrations, whose original seed provenance is less explicit; they are not new matched quantitative evidence.""",
        ),
        (
            "Reproducibility and validation",
            """Start with the locked Python 3.12 environment; install CPU/dev dependencies and the optional deployment group on supported platforms. The read-only artifact audit rechecks scientific arithmetic and hashes without running policies. The integrated pytest suite validates small training/resume, quantization, normalization, evaluation and export contracts; it is a release gate, not a repeat of the research campaign. See docs/v1/REPRODUCIBILITY.md and results/v1_release/VALIDATION.md for exact commands, actual integrated counts, skips and failed sandbox attempt. Original distillation/deployment reports remain supporting artifacts.

The public source repository does not include all ignored checkpoints/datasets. The local artifact manifest lists exact files, sizes and SHA-256 hashes; the representative bundle is available at https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0 with pinned archive and member checksums. A fresh clone alone cannot reproduce trained-policy results without those assets. Full training, deployment benchmarks and media rendering are separate optional workflows, never part of the read-only gate.""",
        ),
        (
            "Limitations, conclusions and future work",
            """This is a bounded empirical investigation, not a novel state-of-the-art algorithm. Three training seeds, short continuation budgets, reused episode seeds and seed-0 deployment limit generality. Historical signed/unsigned grids and unequal training budgets require explicit labels. No physical robot, embedded integer accelerator, energy instrumentation or Neural Engine deployment was tested. CUDA and Linux rendering were not validated by the Mac gate. Core ML conversion exceeds the converter’s tested Torch range; existing load/parity/rollout evidence is narrower than universal compatibility.

QAT improves low-bit numerical robustness in a task-dependent way. KD+RL is mixed. Compressed storage can be useful without faster inference or proportional runtime-memory savings. The measured low-latency default is optimized ONNX FP32. V1 scientific scope is finished. Possible V2 work includes physical control, embedded targets and device-resident execution, but none is implemented or promised by this release.""",
        ),
        (
            "References and provenance",
            """SAC: Haarnoja et al. (2018), https://proceedings.mlr.press/v80/haarnoja18b.html
HER: Andrychowicz et al. (2017), https://arxiv.org/abs/1707.01495
Integer quantization background: Jacob et al. (2018), https://arxiv.org/abs/1712.05877
These methods are background, not novelty claims. Backend-specific evidence and version-pinned ORT source/license are preserved in results/deployment_report/analysis/source/. MIT project license and legitimate third-party acknowledgments remain intact. This report is derived from scientific_audit.json, the recorded CSVs and frozen manifests; no unsupported values are inserted into comparison tables.""",
        ),
    ]
    md = [
        "# Low-precision robotic control: V1 research report",
        "\nV1 release: https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0.\n",
    ]
    for title, text in sections:
        md.extend(["## " + title, "", text, ""])
    md.extend(["## Verified comparison figures", ""])
    for f in figure_list:
        md.extend([f"![{f['caption']}]({f['file']})", "", f["caption"], ""])
    md.extend(
        [
            "## Interactive data sources",
            "",
            "Exact tables are available in `results_summary.json` and the standalone HTML selectors. Supporting reports: `../distillation_v1/heldout/REPORT.md` and `../deployment_report/REPORT.md`.",
        ]
    )
    (ROOT / "REPORT.md").write_text("\n".join(md) + "\n")
    nav = "".join(f'<a href="#s{i}">{html.escape(t)}</a>' for i, (t, _) in enumerate(sections))
    body = []
    for i, (title, text) in enumerate(sections):
        content = "".join(
            "<p>" + html.escape(p).replace("\n", "<br>") + "</p>" for p in text.split("\n\n")
        )
        if title in [
            "Quantization and training methods",
            "Statistics and comparison limits",
            "Exactly which precision executes",
        ]:
            content = (
                "<details open><summary>Method and qualifications</summary>"
                + content
                + "</details>"
            )
        body.append(f'<section id="s{i}"><h2>{html.escape(title)}</h2>{content}</section>')
    figures_html = "".join(
        f'<figure><img loading="lazy" src="{image_data(ROOT / f["file"], "image/png")}" alt="{html.escape(f["caption"])}"><figcaption>{html.escape(f["caption"])}</figcaption></figure>'
        for f in figure_list
    )
    media = json.loads(Path("assets/v1/media_manifest.json").read_text())
    videos = "".join(
        f'<figure><video controls preload="none" src="{image_data(m["file"], "video/mp4")}"></video><figcaption>{html.escape(m["selection_rule"])} Seed {m["seed"]}. Illustration only.</figcaption></figure>'
        for m in media
    )
    historical_videos = "".join(
        '<figure><video controls preload="none" src="'
        + image_data(path, "video/mp4")
        + '"></video><figcaption>Historical '
        + label
        + "; retained demonstration, not new matched held-out evidence.</figcaption></figure>"
        for path, label in [
            ("assets/fetch_reach_ptq4_vs_qat4.mp4", "FetchReach PTQ4 versus QAT4"),
            ("assets/fetch_push_ptq5_vs_qat_scratch5.mp4", "FetchPush PTQ5 versus QAT scratch5"),
        ]
    )
    videos += historical_videos
    css = """body{margin:0;color:#233342;background:#f5f7fa;font:17px/1.65 Georgia,serif}header{background:#163e60;color:white;padding:64px max(6vw,24px)}h1{font-size:clamp(32px,5vw,60px);line-height:1.12;max-width:850px;font-weight:500}h2,h3,nav,select,label,summary,table{font-family:Arial,sans-serif}h2{font-size:27px;line-height:1.25;color:#163e60}header p{max-width:770px}nav{position:sticky;top:0;background:white;display:flex;overflow:auto;gap:20px;padding:12px 24px;border-bottom:1px solid #bcc9d4;font-size:13px;z-index:2}a{color:#235789}nav a{white-space:nowrap}main{max-width:1100px;margin:auto;padding:32px 24px}section{scroll-margin-top:65px;margin:38px 0}section p{max-width:850px}figure{margin:35px 0}img,video{width:100%;height:auto;background:white}figcaption{font:14px/1.5 Arial,sans-serif;color:#455b6c;padding:10px 0;max-width:950px}table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #ced7df;text-align:left}th{background:#e8eff5;position:sticky;top:0}select{padding:8px;margin:8px 20px 12px 6px;font-size:14px}.scroll{overflow:auto;max-height:560px}details{background:#eaf0f5;padding:16px}summary{cursor:pointer;font-size:15px}footer{border-top:1px solid #bcc9d4;padding:25px;font:14px Arial,sans-serif}button:focus,select:focus,a:focus,summary:focus{outline:3px solid #c35a25} .warning{border-left:5px solid #b44724;padding-left:20px} @media(max-width:650px){header{padding:30px 20px}main{padding:16px}table{font-size:12px}}"""
    selectors = (
        """<section id="comparisons"><h2>Inspect the verified comparisons</h2><p>Historical training, held-out distillation and deployment are separate comparison families. Select a family before comparing rows. Success is a fraction; bytes are serialized package size; latency is synchronized batch-1 µs. Empty fields are not measured.</p><label>Family<select id="family"><option value="distillation">Held-out distillation</option><option value="historical">Historical corrected QAT</option><option value="deployment">Deployment</option></select></label><label>Task<select id="task"><option value="all">Both tasks</option><option value="reach">Reach</option><option value="push">Push</option></select></label><label>Precision<select id="bits"><option value="all">All source grids</option>"""
        + "".join(f'<option value="{b}">{b} bits</option>' for b in [2, 3, 4, 5, 6, 8, 32])
        + """</select></label><label>Method / runtime<select id="method"><option value="all">All</option></select></label><p id="count" aria-live="polite"></p><div class="scroll"><table><thead id="thead"></thead><tbody id="tbody"></tbody></table></div></section>"""
    )
    data = json.dumps(machine, allow_nan=False).replace("</", "<\\/")
    js = (
        """const DATA="""
        + data
        + """;const el=id=>document.getElementById(id);function render(reset=false){const family=el('family').value;const rows=DATA[family];const key=family==='deployment'?'backend':'method';if(reset){el('method').replaceChildren(new Option('All','all'),...Array.from(new Set(rows.map(r=>r[key]))).sort().map(x=>new Option(x,x)));}const out=rows.filter(r=>(el('task').value==='all'||(r.task||r.case.split('_')[0])===el('task').value)&&(el('bits').value==='all'||String(r.bits??r.source_grid_bits)===el('bits').value)&&(el('method').value==='all'||r[key]===el('method').value));const cols=family==='deployment'?['group','case','backend','source_grid_bits','stored_weight_bits','serialized_bytes','resident_weight_bytes','median_us','p95_us','p99_us','success_rate','reference_success_rate','execution']:family==='historical'?['task','method','bits','n_seeds','mean','ci_low','ci_high']:['task','bits','method','n_seeds','success_rate','success_rate_seed_bootstrap_low','success_rate_seed_bootstrap_high'];el('thead').replaceChildren();const tr=document.createElement('tr');cols.forEach(c=>{const th=document.createElement('th');th.textContent=c;tr.append(th)});el('thead').append(tr);el('tbody').replaceChildren();out.forEach(r=>{const tr=document.createElement('tr');cols.forEach(c=>{const td=document.createElement('td');const v=r[c];td.textContent=v==null?'—':typeof v==='number'?Number(v.toPrecision(6)).toString():v;tr.append(td)});el('tbody').append(tr)});el('count').textContent=out.length+' recorded comparison rows; repeated controls are retained.';}['task','bits','method'].forEach(id=>el(id).addEventListener('change',()=>render()));el('family').addEventListener('change',()=>render(true));render(true);"""
    )
    page = (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Low-precision robotic control | V1 research</title><style>{css}</style><header><h1>When fewer bits help robotic control—and when they do not</h1><p>Quantization, teacher-initialized distillation and actual deployment of SAC/HER actors in FetchReach and FetchPush.</p><p>V1 research release. Simulation only. No dependable batch-1 low-bit acceleration demonstrated on M5.</p></header><nav><a href="#comparisons">Compare results</a><a href="#figures">Figures</a><a href="#videos">Demonstrations</a>{nav}</nav><main>'
        + "".join(body)
        + selectors
        + f'<section id="figures"><h2>Research figures</h2>{figures_html}</section><section id="videos"><h2>Matched demonstrations</h2>{videos}</section></main><footer>All comparison data, figures and five videos are embedded. No service, backend, CDN or network connection is required. Supporting raw records remain in the repository.</footer><script>'
        + js
        + "</script></html>"
    )
    (ROOT / "REPORT.html").write_text(page)
    print(
        f"Built {len(sections)} report sections, {len(figure_list)} PNG/SVG figure pairs, 5 embedded videos"
    )


if __name__ == "__main__":
    build()
