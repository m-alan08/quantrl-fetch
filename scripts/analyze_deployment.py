#!/usr/bin/env python3
"""Bounded post-hoc analysis of saved deployment measurements; no inference or training."""

from __future__ import annotations

# ruff: noqa: E501 -- Report prose is kept readable as complete source lines.
import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

ARITHMETIC = {
    "torch_reference": "FP32 / fake quantization (research reference)",
    "torch_fp32": "FP32",
    "torchscript_fp32": "FP32, compiled graph",
    "torch_fp16": "FP16 operands; internal accumulation opaque",
    "torch_int8": "INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8",
    "packed4_load_fp32": "Unpack once to FP32; FP32 matmul",
    "ort_fp32": "FP32 FusedGemm",
    "ort_fp16": "FP16 file / mixed graph; measured FP32 FusedGemm",
    "ort_int8": "INT8 dot / INT32; FP32 elementwise",
    "ort_packed4": "W4 unpack/dequantize during execution; FP32 multiply/accumulate",
    "mlx_fp32": "FP32, TF32 disabled",
    "mlx_fp16": "FP16 operands; internal accumulation opaque",
    "mlx_packed4": "Packed W4 / FP32 input; Metal kernel, ISA not verified",
    "coreml_fp32": "FP32 graph; Core ML CPU",
    "coreml_fp16": "FP16 graph; internal promotions opaque",
    "coreml_w4": "New W4 weight-only PTQ; floating-point Core ML computation",
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_outcomes(actual, reference):
    a = {r["seed"]: r["success"] for r in actual}
    b = {r["seed"]: r["success"] for r in reference}
    if len(a) != len(actual) or len(b) != len(reference) or a.keys() != b.keys():
        raise ValueError("Paired success analysis requires unique matching episode seeds")
    return {
        "paired_wins": sum(a[k] > b[k] for k in a),
        "paired_losses": sum(a[k] < b[k] for k in a),
    }


def precision_comparison(rows, report):
    single = [r for r in rows if r["batch_size"] == 1]
    indexed = {(r["group"], r["case"], r["backend"]): r for r in single}
    output = []
    for r in single:
        backend = r["backend"]
        prefix = backend.split("_")[0]
        if prefix not in ("ort", "mlx", "coreml"):
            prefix = "torch"
        baseline = indexed.get((r["group"], r["case"], prefix + "_fp32"))
        reference = indexed[("deployment", r["case"], "torch_reference")]
        actual = read(
            Path("results") / r["group"] / "workers/heldout" / f"{r['case']}__{backend}__0.json"
        )
        ref = read(
            Path("results/deployment/workers/heldout") / f"{r['case']}__torch_reference__0.json"
        )
        output.append(
            {
                "group": r["group"],
                "case": r["case"],
                "backend": backend,
                "source_grid_bits": r["source_weight_bits"],
                "stored_weight_bits": r["weight_storage_bits"],
                "execution": ARITHMETIC[backend],
                "serialized_bytes": r["serialized_bytes"],
                "encoded_weight_bytes": r["encoded_weight_bytes"],
                "resident_weight_bytes": r["resident_weight_bytes"],
                "storage_reduction_vs_same_runtime_fp32": None
                if backend == "torch_reference" or baseline is None
                else baseline["serialized_bytes"] / r["serialized_bytes"],
                "median_us": r["median_us"],
                "p95_us": r["p95_us"],
                "p99_us": r["p99_us"],
                "repeat_medians_us": r["repeat_medians_us"],
                "speed_ratio_vs_same_runtime_fp32": None
                if baseline is None
                else baseline["median_us"] / r["median_us"],
                "preprocess_inference_median_us": r["preprocess_inference_median_us"],
                "reference_success_rate": reference["success_rate"],
                "success_rate": r["success_rate"],
                "success_delta_pp": round(100 * (r["success_rate"] - reference["success_rate"]), 8),
                "mean_final_distance_m": r["mean_final_distance"],
                "reference_final_distance_m": reference["mean_final_distance"],
                "trajectory_action_mse": actual["source_action_mse_on_deployed_trajectory"],
                "representative_max_action_error": r["max_action_error"],
                **paired_outcomes(actual["outcomes"], ref["outcomes"]),
            }
        )
    return output


def batch_comparison(rows):
    indexed = {(r["group"], r["case"], r["backend"], r["batch_size"]): r for r in rows}
    output = []
    for r in rows:
        if r["batch_size"] != 1:
            continue
        for batch in (1, 8, 64):
            target = indexed.get((r["group"], r["case"], r["backend"], batch))
            if target is None:
                continue
            prefix = r["backend"].split("_")[0]
            if prefix not in ("ort", "mlx", "coreml"):
                prefix = "torch"
            baseline = indexed.get((r["group"], r["case"], prefix + "_fp32", batch))
            output.append(
                {
                    "group": r["group"],
                    "case": r["case"],
                    "backend": r["backend"],
                    "batch_size": batch,
                    "median_call_us": target["median_us"],
                    "median_call_us_per_action": target["median_us"] / batch,
                    "throughput_actions_per_second": target["throughput_actions_per_second"],
                    "throughput_gain_vs_batch1": target["throughput_actions_per_second"]
                    / r["throughput_actions_per_second"],
                    "median_speed_ratio_vs_same_runtime_fp32": None
                    if baseline is None
                    else baseline["median_us"] / target["median_us"],
                }
            )
    return output


def kernel_inventory():
    rows = []
    for root in ("deployment", "deployment_ort4"):
        directory = Path("results") / root / "workers/profile"
        for p in sorted(directory.glob("*__0.json")):
            profile = read(p)
            if "optimized_ops" not in profile:
                continue
            counts = Counter(profile["optimized_ops"])
            case = p.name.split("__")[0]
            rows.append(
                {
                    "group": root,
                    "case": case,
                    "backend": profile["backend"],
                    "node_count": len(profile["optimized_ops"]),
                    "counts": dict(counts),
                    "profile": str(p),
                    "warning": "One instrumented first call; node counts are evidence, durations do not partition warm latency",
                }
            )
    return rows


def model_dimensions():
    rows = []
    for case in ("reach_qat4", "push_qat4"):
        path = Path("runs/deployment_m5") / case / "torch_fp32/manifest.json"
        spec = read(path)
        shapes = [layer["shape"] for layer in spec["layers"]]
        weights = sum(n * k for n, k in shapes)
        biases = sum(n for n, _ in shapes)
        rows.append(
            {
                "case": case,
                "linear_shapes_output_by_input": shapes,
                "weights": weights,
                "biases": biases,
                "fp32_weight_bias_bytes": 4 * (weights + biases),
                "macs_per_action": weights,
                "matmul_flops_per_action": 2 * weights,
                "ideal_fp32_weight_only_flops_per_byte_batch1": 0.5,
                "ideal_fp32_weight_only_flops_per_byte_batch64": 32.0,
                "first_layer_k": shapes[0][1],
                "ort_first_layer_padded_k": ((shapes[0][1] + 31) // 32) * 32,
                "mlx_first_layer_padded_k": ((shapes[0][1] + 63) // 64) * 64,
            }
        )
    return rows


def md_table(headers, rows):
    def clean(x):
        return str(x).replace("|", "/").replace("\n", " ")

    return (
        "| "
        + " | ".join(headers)
        + " |\n| "
        + " | ".join("---" for _ in headers)
        + " |\n"
        + "".join("| " + " | ".join(clean(x) for x in row) + " |\n" for row in rows)
    )


def html_table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def analyze(report: Path):
    output = report / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    rows = read(report / "benchmark_summary.json")
    comparisons = precision_comparison(rows, report)
    batches = batch_comparison(rows)
    kernels = kernel_inventory()
    dims = model_dimensions()
    payload = {
        "comparison": comparisons,
        "batch_comparison": batches,
        "kernel_inventory": kernels,
        "model_dimensions": dims,
        "new_training_steps": 0,
        "new_task_evaluations": 0,
        "new_latency_benchmarks": 0,
        "targeted_stack_samples": {
            "count": 2,
            "sample_seconds_each": 1,
            "purpose": "Identify existing INT4 kernel call path only",
        },
        "skipped_tests": [
            {
                "count": 2,
                "category": "FP32 source -> INT8 export",
                "reason": "Refuses implicit new quantization",
                "impact": "Intentional unsupported combinations; rejection tests pass",
            },
            {
                "count": 4,
                "category": "Non-4-bit source -> packed4",
                "reason": "Refuses changing precision to fit nibble format",
                "impact": "Intentional unsupported combinations; valid W4 paths pass",
            },
            {
                "count": 10,
                "category": "CUDA device tests",
                "reason": "CUDA unavailable on M5",
                "impact": "No CUDA correctness/reproducibility claim; CPU/MPS tests ran",
            },
            {
                "count": 2,
                "category": "EGL/OSMesa headless rendering",
                "reason": "Linux-only graphics APIs",
                "impact": "No effect on headless inference; Linux rendering portability unverified",
            },
        ],
    }
    (output / "findings.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_csv(
        output / "precision_comparison.csv",
        [{**r, "repeat_medians_us": json.dumps(r["repeat_medians_us"])} for r in comparisons],
    )
    write_csv(output / "batch_comparison.csv", batches)
    short = []
    for case in ("reach_qat4", "push_qat4"):
        for backend in ("ort_fp32", "ort_int8", "ort_packed4"):
            r = next(
                r
                for r in comparisons
                if r["group"] == "deployment_ort4" and r["case"] == case and r["backend"] == backend
            )
            short.append(
                [
                    case,
                    backend,
                    f"{r['source_grid_bits']}/{r['stored_weight_bits']}",
                    f"{r['serialized_bytes'] / 1024:.2f}",
                    f"{r['storage_reduction_vs_same_runtime_fp32']:.2f}×",
                    f"{r['median_us']:.2f}",
                    f"{100 * r['success_rate']:.0f}% ({r['success_delta_pp']:+.0f} pp)",
                ]
            )
    short_headers = [
        "Source",
        "Execution variant",
        "Grid/stored bits",
        "Deployment KiB",
        "Size reduction",
        "B1 median µs",
        "Success vs source",
    ]
    storage = []
    for backend in ARITHMETIC:
        selected = [
            r
            for r in comparisons
            if r["backend"] == backend and r["storage_reduction_vs_same_runtime_fp32"] is not None
        ]
        if not selected:
            continue
        ratios = [r["storage_reduction_vs_same_runtime_fp32"] for r in selected]
        sizes = [r["serialized_bytes"] / 1024 for r in selected]
        storage.append(
            [
                backend,
                str(selected[0]["stored_weight_bits"]),
                f"{min(sizes):.2f}–{max(sizes):.2f}",
                f"{min(ratios):.2f}–{max(ratios):.2f}×",
                ARITHMETIC[backend],
            ]
        )
    storage_headers = [
        "Variant",
        "Stored bits",
        "Actual package KiB range",
        "Reduction vs own FP32",
        "Arithmetic / unpacking",
    ]
    success = []
    for case in dict.fromkeys(r["case"] for r in comparisons):
        g = [r for r in comparisons if r["case"] == case]
        ref = g[0]["reference_success_rate"]
        for backend in dict.fromkeys(r["backend"] for r in g):
            chosen = [r for r in g if r["backend"] == backend]
            # All groups remain in CSV; show ranges for repeated controls here.
            rates = [100 * r["success_rate"] for r in chosen]
            deltas = [r["success_delta_pp"] for r in chosen]

            def fmt(v):
                return f"{min(v):.0f}" if min(v) == max(v) else f"{min(v):.0f}–{max(v):.0f}"

            success.append(
                [
                    case,
                    f"{100 * ref:.0f}%",
                    backend,
                    fmt(rates) + "%",
                    fmt(deltas) + " pp",
                    "/".join(str(r["paired_wins"]) for r in chosen),
                    "/".join(str(r["paired_losses"]) for r in chosen),
                ]
            )
    success_headers = [
        "Source checkpoint",
        "Reference",
        "Export",
        "Success",
        "Change",
        "Paired wins",
        "Paired losses",
    ]
    batch_rows = []
    for case in ("reach_qat4", "push_qat4"):
        for backend in (
            "ort_fp32",
            "ort_int8",
            "ort_packed4",
            "mlx_fp32",
            "mlx_packed4",
            "torch_fp32",
            "torch_int8",
        ):
            group = "deployment_ort4" if backend.startswith("ort") else "deployment"
            g = [
                r
                for r in batches
                if r["group"] == group and r["case"] == case and r["backend"] == backend
            ]
            if len(g) != 3:
                continue
            g.sort(key=lambda r: r["batch_size"])
            batch_rows.append(
                [
                    case,
                    backend,
                    " / ".join(f"{r['median_call_us']:.2f}" for r in g),
                    " / ".join(f"{r['throughput_actions_per_second'] / 1000:.1f}" for r in g),
                    f"{g[-1]['throughput_gain_vs_batch1']:.1f}×",
                ]
            )
    batch_headers = [
        "Source",
        "Variant",
        "B1 / B8 / B64 median call µs",
        "B1 / B8 / B64 thousand actions/s",
        "B64 throughput gain vs B1",
    ]
    node_rows = []
    for case in ("reach_qat4", "push_qat4"):
        for backend in ("ort_fp32", "ort_int8", "ort_packed4"):
            r = next(
                r
                for r in kernels
                if r["group"] == "deployment_ort4" and r["case"] == case and r["backend"] == backend
            )
            node_rows.append(
                [
                    case,
                    backend,
                    r["node_count"],
                    ", ".join(f"{k}×{v}" for k, v in r["counts"].items()),
                ]
            )
    node_headers = ["Source", "Graph", "CPU kernel nodes", "Saved optimized operator inventory"]
    full_headers = [
        "Group/source",
        "Variant",
        "Grid/stored bits",
        "KiB",
        "Size ratio",
        "B1 median/P95/P99 µs",
        "Success Δ pp",
        "Goal error m",
        "Arithmetic",
    ]
    full_rows = [
        [
            r["group"] + "/" + r["case"],
            r["backend"],
            f"{r['source_grid_bits']}/{r['stored_weight_bits']}",
            f"{r['serialized_bytes'] / 1024:.2f}",
            "-"
            if r["storage_reduction_vs_same_runtime_fp32"] is None
            else f"{r['storage_reduction_vs_same_runtime_fp32']:.2f}×",
            f"{r['median_us']:.2f}/{r['p95_us']:.2f}/{r['p99_us']:.2f}",
            f"{100 * r['success_rate']:.0f}% ({r['success_delta_pp']:+.0f})",
            f"{r['mean_final_distance_m']:.5f}",
            r["execution"],
        ]
        for r in comparisons
    ]
    sections = []

    def prose(title, text):
        sections.append((title, text, None, None))

    def table(title, headers, data):
        sections.append((title, None, headers, data))

    prose(
        "Bounded explanation: evidence, not a new sweep",
        """This analysis reuses the 168,300 timed calls and 6,900 held-out rollouts. No policies were trained, no task seeds were reevaluated, and no new latency benchmark was added. Only two one-second stack samples (Reach QAT4, batches 1 and 64) were collected to resolve ONNX INT4 implementation identity; warmup/target loops exist solely to obtain stacks, not new performance results. Original timings, profiles, model files, checkpoints and aggregate CSVs are preserved.

Conclusion: there is a clear storage benefit, but no dependable batch-1 latency win over optimized ONNX FP32 in these small actors. The CPU INT4 path actually converts packed values to floating-point computation; the INT8 path is genuinely integer dot-product execution but adds conversions and less-fused graph work. Small matrices and fixed runtime/preprocessing costs limit the value of faster arithmetic. The relative causal contribution of each cost was not isolated experimentally.""",
    )
    prose(
        "Deployment stage complete — Core ML W4 Push regression",
        """**Core ML W4 Push is not a task-preserving replacement:** success falls from 100/100 for the FP32 source to 87/100 on the same held-out seeds (−13 percentage points; 13 paired losses, zero wins). Mean final goal error rises from 0.02190 m to 0.04257 m. The serialized deployment package shrinks 6.80× to 81.90 KiB, but its 33.21 µs median call latency is essentially unchanged from its same-runtime FP32 control (33.58 µs), and slower than optimized ONNX FP32. This is new weight-only PTQ with floating-point runtime computation, not faithful QAT transfer. Reach W4 retains 100% success but has substantial action deviation; task success alone does not establish parity.

**Keep four measurements separate:** serialized package/encoded weight bytes describe files; retained tensor payload and process RSS describe different runtime-memory quantities (opaque allocator/prepacking buffers prevent an exact isolated footprint); arithmetic precision describes the executed multiply/accumulation; latency is measured at the stated synchronized host boundary. File compression does not prove proportional RAM savings or faster arithmetic. No further experiments are needed for this completed stage; see docs/DEPLOYMENT_HANDOFF.md for local integration and artifact preservation.""",
    )
    table(
        "Precision × storage × latency × task performance: paired ONNX controls",
        short_headers,
        short,
    )
    prose(
        "Experimentally demonstrated explanations",
        """1. **Extra graph dispatch and reduced fusion:** the saved optimized QAT4 FP32 graph uses FusedGemm for each linear (with bias/activation fusion), while INT8 retains casts, explicit MatMulInteger, scale multiplication, bias addition and ReLU/tanh. The node counts below are measured execution-graph facts, not estimates of the fraction of warm latency spent dispatching. The FP32 QAT baseline already performs Div/Round/Clip/Mul, so this is not an unfair comparison against an unquantized policy.
2. **Actual INT4 unpack/dequantization:** matching source and local stack samples identify FP32 compute (details below). INT4 compression removes bytes, not floating-point multiply work; unpacking, scale/offset application and weaker fusion remain.
3. **Fixed host/runtime cost is visible:** normalization+inference medians add roughly several microseconds to the ONNX call boundary. MLX host-to-host calls are hundreds of microseconds even for small actors, and change little as batch rises from 1 to 64; this supports a substantial fixed-cost component. The saved experiment did not separately time GPU kernel execution, transfer, graph construction and synchronization, so none is assigned an exact percentage.
4. **No stable small INT8 win across groups:** primary Reach/Push QAT4 medians are 8.209/10.875 µs FP32 versus 8.791/11.5205 µs INT8; supplemental controls reverse the ordering (9.167/11.542 versus 8.292/11.042 µs). This variability prevents a dependable batch-1 speedup claim. The exact cause of round-to-round shifts (OS scheduling, clocks, temperature, process/cache state) was not instrumented.
5. **FP16 file types are not proof of FP16 arithmetic:** saved ORT CPU profiles show FLOAT FusedGemm input/output types and conversion Casts for FP16 exports. Their numerical approximation costs can remain even when the runtime promotes the multiply.""",
    )
    table("Kernel dispatch evidence (one instrumented first call)", node_headers, node_rows)
    prose(
        "How to interpret the profiles",
        """The original ORT profiles record one instrumented first call per session. Their coarse microsecond durations include first-call and profiler effects; summing them or dividing them by the independent steady-state medians would give a misleading cost breakdown. The two stack samples are also statistical snapshots, not a timing decomposition. Graph counts, provider, operand types and kernel identity are strong evidence; a precise attribution such as “dequantization caused X% of the slowdown” is not supported.""",
    )
    prose(
        "Verified ONNX packed INT4 route on this M5",
        """The installed wheel is ONNX Runtime 1.32.0, build commit fab30a4; source files are pinned to the matching v1.32.0 tag and hashed in analysis/source/manifest.json. The exported nodes set bits=4, block_size=32 and accuracy_level=0, with FP32 activations. GetComputeType<float> selects SQNBIT_CompFp32 unless accuracy_level=4 requests the available INT8 path.

**Batch 1, directly sampled:** the installed library executes sqnbitgemm_neon::SQ4BitGemmM1Kernel_CompFp32. Its matching implementation masks/shifts packed nibbles, converts them into float vectors, subtracts the zero point, multiplies by FP32 scales and accumulates with vfmaq_f32. Dequantization is interleaved in the GEMV loop; this is not a persistent full FP32 weight copy and is not native INT4 integer multiply/accumulate.

**Batch 64, directly sampled:** SQ4BitGemm_CompFp32 calls SQ4BitBlkDequantBForSgemm_CompFp32 and FP32 SGEMM assembly. The source dequantizes N=32-column tiles into a reusable float scratch buffer before SGEMM. This occurs during execution, rather than simply unpacking all weights once at session load. Batch 8 follows the matching multirow source branch; it was not separately stack-sampled.

Prepacking at initialization is a separate layout transformation; it does not eliminate execution-time conversion in the sampled CompFp32 route. The scratch for K=256, N-tile=32 is 32 KiB (ceil(K/32)×32×32×4), reused across tiles; it is not an entire resident FP32 model. Do not extrapolate this conclusion to a different accuracy level, runtime build, CPU, CUDA kernel or Neural Engine. The explicit MatMulInteger export is a different, genuine INT8/INT32 route.""",
    )
    prose(
        "Plausible mechanisms that were not proven by these measurements",
        """**Cache and bandwidth:** repeated warm actors have only about 275 KiB (Reach) or 547 KiB (Push) of FP32 weight+bias payload. Cache residency is plausible, reducing the value of fewer DRAM bytes, but no cache-hit or memory-controller counters were collected. We cannot identify either DRAM bandwidth or cache bandwidth as the measured bottleneck. Dividing model bytes by wall time would not measure hardware bandwidth.

**Small matrix efficiency:** Reach uses 13→256→256→4 and Push 28→256→256→256→4: only 69,888 or 139,264 MACs per action. Batch 1 is matrix-vector-like; the tiny input widths and four-output head can underutilize SIMD tiling and amortize packing poorly. Those dimensions are measured, but their isolated latency effect was not benchmarked.

**Packing metadata/padding:** original first-layer K=13/28 becomes stored K=32 for ORT packed blocks or K=64 for MLX. Existing per-output scales are repeated over groups; MLX also stores affine offsets. This demonstrably reduces the package compression below the ideal 8× for FP32→W4. Whether padding itself is a dominant execution cost was not measured; ORT still receives the original K. MLX uses zero-padded activations to match its stored group width.

**Host and Python overhead:** the API includes finite-input checks, framework dispatch, NumPy conversion, and Metal synchronization. Their existence and included boundaries are certain; the claim that any one component alone dominates would need additional isolated experiments. No such sweep was undertaken.""",
    )
    table("Actual storage reductions for every supported export format", storage_headers, storage)
    prose(
        "Storage accounting and precision qualifications",
        """Every package number includes the actual required model/weight files, normalization manifest and deployment descriptor; unused profiling models are excluded. Ratios use the same runtime, source checkpoint and timing group FP32 export, not the oversized training checkpoint. Ranges span the applicable source cases, whose architectures differ; the full table/CSV provides every exact byte count.

Encoded initializer/weight payload bytes and retained tensor payload estimates remain separate in precision_comparison.csv. Core ML and ORT internal allocator/prepacking residency is opaque. Storage-only packed4_load_fp32 expands its weights back to FP32; it therefore has compressed files without low-bit resident matrices or arithmetic. INT8 containers occupy 8 bits even for 4/5-bit trained grids. Core ML W4 is a separately labeled new weight-only PTQ recipe, not faithful QAT transfer; FP16 variants are approximations. Five-bit nibble packing was correctly refused. Savings in a sub-MiB model do not establish meaningful 16-GiB system-memory savings, and total process RSS includes much larger libraries.""",
    )
    table("Existing larger-batch trade-offs (no new measurements)", batch_headers, batch_rows)
    prose(
        "What changes with batching",
        """ONNX INT8 improves QAT4 batch-8 median latency over its own FP32 controls in both timing groups (about 1.13–1.28×), while at batch 64 it loses that advantage. In the supplemental group, Reach INT8 B64 is 47.81 versus 41.67 µs FP32; Push is 80.44 versus 62.38 µs. Packed ONNX INT4 remains slower at B8 and B64: 105.21 versus 41.67 µs (Reach B64), and 190.48 versus 62.38 µs (Push B64).

MLX latency is nearly flat across these batches and throughput rises strongly, consistent with amortizing fixed cost, but its B64 throughput still trails the measured optimized CPU FP32 path. An independent single robot cannot use a 64-action batch to reduce its next-action delay. Batch throughput can matter for many independent robots/environments; temporal batching adds waiting or changes control semantics.

Throughput is batch/mean measured call time; it is not the reciprocal of median latency. The table reports both without conflating them. Larger-batch task success was not evaluated: all closed-loop performance comparisons use B1. These data do not test fully GPU-resident inputs or asynchronous pipelines.""",
    )
    table("Closed-loop success relative to each source checkpoint", success_headers, success)
    prose(
        "Task-performance interpretation",
        """Each row uses the same 100 held-out seeds per source (12,000,000–12,000,099), teacher/training seed 0. Changes are absolute percentage points; paired wins/losses compare the exact same episode seed list, not independent estimates. Repeated control groups are shown as ranges/slash-separated counts and are not additional independent tasks. Per-episode records, final distance and action discrepancy are retained in the full CSV.

The faithful INT8 and packed paths generally track their source's success; Reach QAT4 stays at 100%. Push QAT4 reference/CPU INT4 are 61%, MLX packed is 62%; the single paired gain does not establish improved policy quality. Tiny accumulation differences can change a nonlinear closed-loop trajectory, so “faithful grid” is not a promise of bitwise-identical trajectories. FP16 and new Core ML PTQ may have large action errors without always lowering success; success alone is not numerical parity. Comparing Push QAT4's task score with the FP32 teacher also changes the learned source policy, not merely the backend.""",
    )
    prose(
        "Review of all 18 skipped tests",
        """**2 intentional FP32→INT8 combinations:** torch_int8 and ort_int8 do not silently calibrate/requantize an FP32 source. These cases were outside the supported source/backend contract; explicit rejection tests pass. Genuine QAT INT8 parity executes at 4 and 8 bits in pytest, and existing 5-bit deployment artifacts have real parity and closed-loop results.

**4 intentional non-W4→packed4 combinations:** packed4_load_fp32 and ort_packed4 with source widths 32 or 8 would require changing the trained quantization. The cases were skipped deliberately; rejection checks and positive W4 packing/parity tests ran. These do not conceal an unsupported W4 kernel.

**10 unavailable CUDA cases:** device resolution (1), SAC update at four bit widths (4), quantized gradients (1), FP32 PTQ equality (1), checkpoint-to-CPU loading (1), seeded repeatability (1), and exact resume (1). CUDA is absent on Apple M5. CPU/MPS versions ran; no CUDA portability, speed or reproducibility is established. These skips do not affect the CPU/Metal/Core ML/ONNX M5 measurements.

**2 Linux-only EGL/OSMesa render cases:** graphics backends are unavailable on macOS. Headless policy inference does not render, and the automatic macOS rendering test passed. Linux rendering portability remains unverified by this Mac run.

The recorded suite is 366 passed, 18 skipped, zero failures, with QUANTRL_DEPLOYMENT_METAL_TESTS=1; no Metal parity case was skipped. Separate coverage limits still matter: Core ML correctness is supported by actual export/parity/closed-loop artifacts rather than a dedicated pytest backend matrix; the converter warns that this torch version exceeds its tested range. The tests do not certify all library/OS versions, batched closed-loop behavior, energy, or other hardware. Twelve warnings are TorchScript deprecations, not skipped cases or permission failures.""",
    )
    prose(
        "What reasonably generalizes—and what does not",
        """General principles: storage precision does not determine arithmetic precision; dequantization/conversion/fixed-dispatch costs can erase arithmetic gains; fusion and batching affect the break-even point; a like-for-like runtime baseline is essential; a model's task score is not proof of numerical parity.

Specific findings: the actual timings and group-order reversals, 13/28-input and four-output shapes, sub-MiB working sets, the sampled ORT 1.32.0 ARM CompFp32 paths, Core ML CPU_ONLY, and this host-synchronous MLX implementation on M5. We cannot transfer the latency conclusion to large networks, recurrent/attention policies, different CPU kernels/accuracy levels, Neural Engine, integer-only hardware, or GPU-resident multi-robot workloads. The precise causal shares of cache behavior, unpacking, operator dispatch and thermal/OS noise remain unmeasured.

For these saved actors and the tested synchronous B1 boundary, optimized ONNX FP32 remains the simplest low-latency default. Choose low-bit exports when deployment/transfer storage matters, while retaining the measured precision and task-performance qualifications. No universal “quantization never helps” conclusion is warranted.""",
    )
    table("All 69 exact precision/storage/latency/performance comparisons", full_headers, full_rows)
    prose(
        "Evidence and reproducibility of this bounded analysis",
        """Generated by scripts/analyze_deployment.py from unchanged benchmark_summary.json, original worker profiles/held-out outcomes, and export manifests. precision_comparison.csv, batch_comparison.csv and findings.json contain the derived numbers. The old profiles are not treated as steady-state cost decomposition. New stack samples and version-matched source are under analysis/.

Matching implementation: https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc (GetComputeType); https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/mlas/lib/qnbitgemm.cpp (SQ4BitGemm_CompFp32); https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/mlas/lib/sqnbitgemm_kernel_neon_fp32.cpp (nibble reconstruction, scale and vfmaq_f32). Microsoft source is MIT licensed; pinned copies, hashes and license are retained. Local samples identify these symbols in the installed library. Sample counts are not asserted as precise latency percentages.

Regenerate findings with `.venv/bin/python scripts/analyze_deployment.py`, then update only report text/HTML with `.venv/bin/python scripts/report_deployment.py --analysis-only`. This mode preserves original plots and all benchmark summaries. Re-running stack sampling is unnecessary to regenerate the explanation.""",
    )
    md = (
        "\n\n".join(
            "### " + title + "\n\n" + (text if text else md_table(headers, data))
            for title, text, headers, data in sections
        )
        + "\n"
    )
    html_parts = [
        '<section id="bounded-analysis"><h2>Why low precision did not reliably win at batch 1</h2><p class="note">BOUNDED ANALYSIS · ORIGINAL MEASUREMENTS PRESERVED · TWO TARGETED STACK SAMPLES</p>'
    ]
    for title, text, headers, data in sections:
        html_parts.append("<h3>" + html.escape(title) + "</h3>")
        if text:
            html_parts.extend(
                "<p>"
                + re.sub(
                    r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", html.escape(p).replace("\n", " ")
                )
                + "</p>"
                for p in text.split("\n\n")
            )
        else:
            table_html = html_table(headers, data)
            if title.startswith("All 69") or title.startswith("Closed-loop"):
                table_html = (
                    "<details><summary>Expand full comparison</summary>" + table_html + "</details>"
                )
            html_parts.append(table_html)
    html_parts.append("</section>")
    (output / "FINDINGS.md").write_text(md)
    (output / "findings.html").write_text("\n".join(html_parts))
    print(
        f"Analyzed {len(comparisons)} exports and {len(batches)} batch aggregates; no new inference benchmarks"
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/deployment_report"))
    args = parser.parse_args()
    analyze(args.report)


if __name__ == "__main__":
    main()
