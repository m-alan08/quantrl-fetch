# Integrated V1 validation

Platform: Apple M5, macOS 26.5 arm64, 16 GiB; locked Python 3.12.14 environment.
This is a bounded release gate, not a repeat of the full research campaign.

## Actual integrated test run

**373 passed, 18 skipped, zero failures, 12 warnings in 69.29 seconds.**
This is one complete integrated run, not the sum of branch test counts. The four
new release regressions check outcome-derived summaries, exact deployment tables,
standalone media/caveats and artifact/bundle manifest contracts.

Command:

```sh
QUANTRL_DEPLOYMENT_METAL_TESTS=1 MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest -q -rs
```

`integrated_tests.txt` contains the complete final output. The earlier sandboxed run
showed a test-failure marker and aborted during MLX import before a failure summary
was produced (exit 134); `integrated_tests_sandbox_abort.txt` is retained.
The successful run used normal local device access. No tests were removed or
weakened to obtain a pass. Metal parity tests ran, rather than being skipped.
After the last figure addition, public-data release/analysis checks and actual embedded
JavaScript selectors were rechecked; see `report_tests.txt` and `html_validation.txt`.

## All 18 skips

- 2 FP32-source → INT8 combinations deliberately unsupported: the exporter refuses
  implicit new quantization. Negative rejection tests and supported QAT integer tests ran.
- 4 non-W4-source → nibble-packed combinations deliberately unsupported: packing would
  change the trained grid. Positive W4 and rejection tests ran.
- 10 CUDA tests unavailable on this Mac: device resolution, four SAC precisions,
  gradients, FP32 PTQ equality, CPU checkpoint loading, seed repeatability and resume.
  CPU/MPS versions ran; CUDA portability remains unverified by this gate.
- 2 Linux EGL/OSMesa rendering cases unavailable on macOS. Mac auto-render passed;
  Linux graphics behavior remains outside this local validation.

The 12 warnings are TorchScript deprecations. Core ML conversion separately warns
that the Torch version exceeds its tested range; actual artifacts load/run, but this
does not certify other versions or every Core ML placement/accumulation choice.

## Static, scientific and artifact checks

- Repository-wide Ruff lint and format checks pass (`ruff.txt`, `format.txt`).
- Mypy passes for all 112 configured source files (`mypy.txt`).
- Read-only scientific audit: **3,248 checks, zero failures**, covering historical
  summary means/bootstrap intervals; held-out outcomes and seed means/std; Wilson
  and seed-bootstrap intervals; paired contrasts; provenance hashes; deployment
  worker/pooled timing quantiles and throughput (`scientific_audit.json`).
- Hash verification: **2,677 pre-integration artifact files unchanged**, including all
  **158 original checkpoints**, datasets, existing exports and raw experimental files
  (`artifact_manifest.json`, `artifact_integrity.json`). Missing files fail visibly.
- Six representative FP32/KD/KD+RL checkpoints load with finite bounded deterministic
  actions. ONNX W4/reference max error on the first 32 saved inputs is 1.1921e-7
  for both Reach and Push, below 1e-4; preprocessing matches exactly.
  This is a smoke/parity gate, not a success-rate estimate.
- Representative archive: 48 members, 25,797,810 compressed bytes; member SHA-256
  checks all pass. Archive hash/location are supplied separately; no upload occurred.
- Standalone HTML embeds 11 figure PNGs and five videos. Its actual JavaScript
  family/task/precision/method selectors execute successfully without a backend.
  Figures also have SVG originals. Quantitative table regressions match saved data.
- Three fixed matched videos render six trajectories from frozen actors, including
  two failed Push QAT4/export trajectories and one Core ML failure. These are visual
  illustrations excluded from scientific episode counts.
- Ancestry proves the completed distillation tip is already contained in deployment;
  no divergent merge or shared-module conflict exists. Original branches and main
  remain unchanged. Current branch is `release/v1-integration`.

## Scientific qualifications and remaining limits

The 17,100 held-out rollouts reuse 400 distinct task/episode-seed identifiers. They
are not independent scenarios; deployment repeats training seed 0 only. Three-seed
bootstrap intervals remain descriptive. Unequal historical budgets, grid changes
and short continuation forbid general superiority/convergence claims.

Original historical per-policy confidence bounds cannot all be independently
reconstructed where only per-seed summaries were saved; the release uses audited
seed aggregates and explicitly conditional Wilson intervals where raw episodes exist.
Some original run metadata records a dirty source tree, so a recorded commit alone
is insufficient to reconstruct the run. Exact artifacts/configuration and compatible
current code are required. Seed separation does not prove distributional independence.

No new training campaign or timing/profile sweep was launched. Bounded training
inside existing tests and six media trajectories are not additional scientific trials.
No new held-out policy-score estimates, energy, CUDA, Neural Engine, physical robot
or embedded-accelerator claims were added. Cache/bandwidth and isolated overhead
causes remain unmeasured. Process RSS is not isolated model residency.

No release-critical correctness failure remains. Public trained-policy reproduction
requires publishing the prepared representative bundle through an approved channel;
a fresh source clone alone lacks ignored checkpoint/data/export binaries. CI definitions
were updated, but hosted CI was not run or claimed during local preparation.
