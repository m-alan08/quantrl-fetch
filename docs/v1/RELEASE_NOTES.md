# V1 research release — draft notes

Local candidate only. No tag or release has been published.

## Scope

A completed empirical study of PTQ, QAT, teacher-initialized quantized distillation,
SAC/HER post-training and actual policy deployment in simulated FetchReach/FetchPush.
The integration retains earlier disturbance/detector studies as supporting history.

## Findings

- Numerical robustness is task dependent. Corrected Reach W4A4 QAT fine-tuning
  reaches 100% versus PTQ 88.0%; Push W5A5 scratch reaches 98.7% versus PTQ 86.7%
  in historical three-seed comparisons with unequal training budgets.
- Bounded distillation + RL does not consistently outperform conventional QAT;
  the report preserves both gains and deterioration.
- ONNX INT8 and packed W4 shrink serialized packages 3.59–3.69× and 5.24–5.73×,
  respectively. No dependable B1 speedup over optimized ONNX FP32 is demonstrated
  on Apple M5. ONNX W4 dequantizes for FP32 execution.
- Core ML W4 Push success drops from 100% to 87%. Compression is not task parity.
- Repeated policies/backends account for 17,100 held-out rollouts, not independent
  scenarios: the studies reuse 400 distinct task/episode-seed identifiers.

## Included

Consolidated standalone HTML/Markdown reports, machine-readable tables, eleven figure
pairs, fixed matched demonstration videos, raw results, source/export/runtime code,
artifact/hash manifests, local validation and reproduction guidance. Existing study
reports and original checkpoints are preserved. Large models/datasets remain outside
Git; a verified representative archive is prepared locally for approved asset hosting.

## Compatibility and limitations

Python 3.12 locked environment; CPU contracts and Apple Silicon local validation.
CUDA/Linux rendering and other machines retain explicitly unverified coverage.
Core ML conversion warnings, FP16 approximation, opaque allocator/kernel internals,
three-seed uncertainty, unequal historical budgets and short RL continuation remain
important limits. No energy, physical robot, embedded accelerator or Neural Engine
result is claimed. Existing reports distinguish package storage from runtime memory.

## Publication prerequisites

Obtain approval for the proposed integration/history and artifact distribution.
Back up and retain the recovery copy, choose approved representative-asset hosting,
then explicitly authorize remote push, target-branch integration and any tag/release.
No such public action is part of this preparation.
