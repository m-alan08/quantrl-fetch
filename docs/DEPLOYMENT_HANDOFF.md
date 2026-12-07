# Deployment stage handoff — COMPLETE

Closed 2026-12-07 on the completed deployment research branch. Existing evidence is sufficient;
no further experiments, profiling, benchmarking or retraining were run during closure.
No push, publication, release tag or branch merge was performed.

## Verified findings

- Optimized ONNX CPU FP32 remains the measured synchronous batch-1 latency default
  for these small SAC actors on Apple M5 / 16 GiB. INT8's small B1 gains reverse
  between timing groups. Extra graph nodes/conversions and weaker fusion are
  observed; their individual causal timing shares are unmeasured.
- **Core ML W4 Push regresses from 100/100 to 87/100 held-out successes:** 13 paired
  losses, zero wins. Mean final error rises from 0.02190 to 0.04257 m. Its package
  is 81.90 KiB (6.80× smaller than same-runtime FP32), but B1 median is 33.21 µs
  versus 33.58 µs FP32. It is new weight-only PTQ with floating-point execution,
  not faithful QAT transfer or a task-preserving replacement.
- ONNX INT8 packages shrink 3.59–3.69×; ONNX packed W4 packages shrink 5.24–5.73×.
  These compare slim same-runtime exports, not oversized training checkpoints.
  Serialized package bytes include descriptors; encoded weight bytes are separate.
  Retained tensor payload is not allocator residency; process RSS includes libraries,
  caches and shared pages. Compression does not establish proportional RAM savings.
- ONNX INT8 uses integer dots / INT32 accumulation, then FP32 elementwise operations.
  ONNX Runtime 1.32.0 W4 accuracy_level=0 dequantizes during execution: sampled B1
  FP32 FMA and B64 tiled FP32 SGEMM. This is not native INT4 integer arithmetic.
  ORT FP16 profiles show FP32 FusedGemm plus casts. MLX packed-kernel ISA and
  Core ML accumulation/placement internals remain unverified.
- Faithful exports generally retain their source task results: Reach 100%; Push
  QAT4 61%, QAT5 97%, QAT8 100%. MLX packed Push QAT4 is 62% (one paired win,
  not evidence of improvement). Scores are relative to the same checkpoint;
  FP32 teacher and QAT source scores are different learned policies.
- Existing B8 INT8 timings improve over same-group FP32 by about 1.13–1.28×;
  B64 loses that advantage. Packed ONNX W4 stays slower. MLX amortizes host cost
  with batching but trails CPU FP32 throughput at B64. Single-robot temporal
  batching cannot reduce next-action delay. Batched closed-loop success is untested.

## Evidence and limitations

Reports cover 69 export/control rows, 187 batch aggregates, 168,300 timed calls and
6,900 held-out rollouts; repeated controls/seeds are not independent tasks. Latency
uses synchronized NumPy input/output, warmup and repeated randomized process rounds;
preprocessing and MuJoCo stepping have separate measurements. Three timing repeats
do not establish statistical significance or equal thermal/OS conditions.
Cache residency, bandwidth bottlenecks and small-matrix underutilization are plausible,
not isolated experimentally. No energy, Neural Engine, physical robot, large-model,
other-hardware or GPU-resident workload claim is supported.

Recorded full suite: 366 passed, 18 skipped. Skips comprise 6 deliberately unsupported
source/precision combinations, 10 unavailable CUDA cases and 2 Linux render backends.
No Metal parity skip occurred. Core ML has real export/parity/rollout evidence but
no dedicated pytest backend matrix; converter version warnings remain documented.
Closure checks: 3 analysis-only tests passed; repository Ruff lint/format, changed-file
mypy, standalone HTML filters and diff whitespace checks passed. The full suite was
not rerun because it contains training. Hash comparison verifies 813 preserved
original files, including all 158 audited checkpoints; no changes were found.

## Artifact locations

- [HTML report](../results/deployment_report/REPORT.html),
  [Markdown report](../results/deployment_report/REPORT.md),
  [backend audit](DEPLOYMENT_BACKENDS.md), [fixed protocol](DEPLOYMENT_PROTOCOL.md).
- Raw measurements/profiles/held-out records: `results/deployment/` and
  `results/deployment_ort4/`; original aggregate CSV/JSON and plots:
  `results/deployment_report/`.
- Exact comparisons, evidence, source hashes, skip analysis and preservation ledger:
  `results/deployment_report/analysis/`; final check: `closure_validation.json`.
- Exported models: `runs/deployment_m5/`, `runs/deployment_ort4/` (gitignored).
  Original checkpoints remain in place, including `runs/v2/`. A Git commit does
  not back up these model files; transfer/backup them separately with hashes.
- Implementations: `src/quantrl/deployment/`, `scripts/export_actor.py`,
  `scripts/benchmark_deployment.py`, `scripts/analyze_deployment.py`,
  `scripts/report_deployment.py`; plans: `configs/deployment/{m5,ort4}.json`.

## Reproduction without new experiments

From the repository root with the existing `.venv`:

```sh
.venv/bin/python scripts/analyze_deployment.py
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/python scripts/report_deployment.py --analysis-only
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest tests/test_deployment_analysis.py -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy scripts/analyze_deployment.py scripts/profile_ort_int4_analysis.py scripts/report_deployment.py tests/test_deployment_analysis.py
```

These commands rederive prose/comparison files and run analysis-only checks, not
policy inference. Do not invoke the profiler, benchmark `--stage all`, prepare,
training or full test suite for closure. Historical full experiment commands remain
in the report solely for provenance; a future rerun needs separate authorization,
new artifact directories and immutable held-out plans. Preserve locked dependencies
(`uv.lock`) and recorded hardware/runtime metadata.

## Local commits and integration requirements

Deployment implementation/evidence commits, in dependency order:

- `bcb039d` — exports and CPU/MLX/ONNX/Core ML runtimes.
- `7fa0546` — faithful ONNX packed W4 and precision-aware reports.
- `62cad67` — profiler output, source immutability and measured limits.
- `ea6bb5f` — recorded M5 benchmarks, profiles, task results and reports.
- `2f81600` — bounded analysis, kernel evidence, tests and prominent task regression.

This handoff follows the analysis commit; resolve its own closure commit with
`git log -1 --format='%H %s' -- docs/DEPLOYMENT_HANDOFF.md`.

This historical stage handoff is superseded by the authorized local V1 integration
on `release/v1-integration`; the original stage commits are preserved.
The completed distillation tip was verified as an ancestor; no ongoing experiment
branch was merged. The branch inherits
prior research history (including `6a13740`); inspect the target branch's merge base
and dependency diff before choosing any integration strategy. The listed commits
are a review sequence, not proof they cherry-pick independently of inherited code.
Review only the deployment change set and required dependencies; preserve result
provenance and immutable artifacts. No merge/push/tag/release is authorized by closure.
