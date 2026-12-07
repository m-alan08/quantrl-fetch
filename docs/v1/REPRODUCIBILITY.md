# Reproducing V1

V1 scientific scope is complete. The public release is
https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0.
These workflows separate lightweight verification from full experimental reproduction.

## Environment

Measured: Apple M5 arm64, macOS 26.5, 16 GiB unified memory, Python 3.12.14,
Torch 2.14.1, NumPy 2.5.4, MuJoCo 3.11.0, Gymnasium 1.4.0,
Gymnasium Robotics 1.4.2, ONNX 1.23.2, ONNX Runtime 1.32.0,
Core ML Tools 9.0, MLX 0.32.5, psutil 7.2.2. `uv.lock` is authoritative;
recorded versions are in `results/{deployment,distillation_v1/heldout}/metadata.json`.

```sh
uv sync --locked --python 3.12
# Optional export runtimes; macOS-specific dependencies are platform marked.
uv sync --locked --python 3.12 --group deployment
```

Linux CPU: use `scripts/install.sh cpu`; CUDA/ROCm install plans are documented in
`docs/CLUSTER_RUNBOOK.md`. CUDA behavior is not certified by this Mac gate. MLX
requires Apple Silicon; Core ML requires macOS. ORT deployment requires Python
≥3.11 in this dependency group. EGL/OSMesa checks apply only on Linux. Do not infer
cross-platform latency from this M5 study. Core ML converter warns about the newer
Torch version; actual recorded load/parity/rollout evidence is the compatibility limit.
Checkpoint loading uses trusted local Torch serialization; never load untrusted files.

## 1. Lightweight result verification — no policies executed

A source clone contains CSV/JSON data, plots, reports and videos. It does not contain
all ignored training artifacts. Validate the checked-in reports with:

```sh
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest tests/test_v1_release.py tests/test_deployment_analysis.py -q
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/python scripts/report_v1.py
```

This recomputes figures/text from checked artifact summaries. It does not recreate
training or independently reproduce task scores. The read-only scientific audit
additionally requires the complete local research artifact set:

```sh
.venv/bin/python scripts/audit_v1.py
.venv/bin/python scripts/verify_v1.py
```

Expected outputs: `scientific_audit.json` PASS with zero failed checks and
`verify_v1.py` PASS for all 2,677 original artifact files. Missing files fail visibly.
Means/quantiles are checked to 1e-9–1e-12 as appropriate; exact artifact SHA-256 hashes
must match. This audits saved evidence, not new environment performance.

## 2. Representative checkpoint / deployment gate

The [v1.0.0 release](https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0)
provides `v1-representative-artifacts.tar.gz` and `SHA256SUMS`.
`results/v1_release/representative_bundle.json` pins the archive URL, size, SHA-256
and all 48 member hashes. From a clean checkout, no credentials are required:

```sh
git clone --branch v1.0.0 https://github.com/m-alan08/quantrl-fetch.git
cd quantrl-fetch
uv sync --locked --python 3.12 --group deployment
.venv/bin/python scripts/download_v1_artifacts.py
.venv/bin/python scripts/verify_v1.py --manifest results/v1_release/representative_bundle.json --smoke
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest tests/test_v1_release.py tests/test_deployment_analysis.py -q
node scripts/verify_v1_html.cjs
```

The downloader validates the complete archive and each member before installation,
rejects unsafe members and refuses to overwrite a differing local artifact. It is
idempotent for matching files. For an offline copy, pass `--archive ARCHIVE_PATH`.
Only load trusted, checksum-verified Torch checkpoints.

This checks bundle-member hashes, loads FP32/KD/KD+RL actors for both tasks, checks
finite bounded deterministic actions, exact preprocessing agreement and 32-input
ONNX W4/reference parity per task (max action error ≤1e-4). It does not estimate task
success. See `artifact_integrity.json` for the recorded gate. Near quantizer boundaries,
tiny accumulation changes may flip bins; full saved boundary diagnostics remain in
`results/deployment/exports.json` and `results/deployment_ort4/exports.json`.

The representative bundle is sufficient for these smoke checks and the three new
media comparisons, not the complete 158-checkpoint audit or every original sweep.
It contains project-generated checkpoints, train/validation datasets, inputs, normalization metadata and
selected ONNX/Core ML exports. Keep raw scientific results in Git; distribute these
larger binaries as approved release assets rather than normal Git blobs. The full
local recovery copy remains separate and must not be published wholesale.

## 3. Integrated release validation

```sh
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
QUANTRL_DEPLOYMENT_METAL_TESTS=1 MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest -q -rs
```

The suite includes bounded training/resume and environment tests; it is not a
full experimental campaign. Run Metal/render tests with normal host device access.
The first sandboxed attempt aborted while importing MLX; its log is retained.
Actual integrated totals and all skips are in `results/v1_release/VALIDATION.md`.
CI validates CPU contracts and Linux rendering on its own platform; CI configuration
is not evidence that those hosted jobs ran during this local release preparation.

## 4. Full experimental reproduction — separate optional workflow

Original configurations and commands remain in the supporting reports and
`docs/{DISTILLATION_PROTOCOL,DEPLOYMENT_PROTOCOL}.md`. Training uses
`scripts/train.py`, `scripts/sweep.py`, `scripts/run_distillation.py`; fixed final
held-out evaluation uses `scripts/evaluate_distillation_holdout.py` and
`scripts/evaluate_corrected_qat.py`. Never overwrite frozen sources or reuse held-out
results for selection. Full historical training has unequal budgets: Reach teacher
30k transitions, Push teacher 1M, and explicitly recorded continuation/scratch budgets.
Use fresh output directories for any authorized rerun.

Distillation collection / validation / development / held-out seed offsets are
7M / 8M / 9M / 10M. Deployment development / held-out are 11M / 12M. Held-out seeds
are 100 consecutive episode seeds; training seeds 0,1,2 for distillation, 0 for
deployment. Reused seeds are paired structure, not independent samples.

## 5. Deployment benchmarking — not part of the lightweight gate

Historical plans: `configs/deployment/m5.json`, `configs/deployment/ort4.json`.
The original `scripts/benchmark_deployment.py --plan PLAN --stage STAGE` interface
supports separate export, benchmark and evaluation stages. Held-out preparation is
frozen; use copied plans and fresh directories for an authorized full rerun.
Do not rerun for V1 closure. Conditions, synchronization, warmup, threads, cold-start
boundaries, mean-based throughput and thermal limitations are in the protocol.
Serialized bytes, runtime payload/RSS, arithmetic precision and latency stay separate.
No energy or physical-robot inference should be inferred.

## 6. Media reproduction — optional, not a statistical evaluation

```sh
.venv/bin/python scripts/make_v1_media.py
```

Three matched two-policy clips use fixed selection rules in `assets/v1/media_manifest.json`.
Their six illustrative trajectories are excluded from study episode totals. Existing
historical PTQ/QAT videos have less explicit seed provenance and are labeled as such.
No favorable-outcome selection or additional training is used.
