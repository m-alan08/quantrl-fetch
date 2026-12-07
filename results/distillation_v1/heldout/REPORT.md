# Quantized distillation and SAC + HER: held-out results

## Finding

This is a bounded-budget study. Final policy evaluation split: **held-out**.
This report contains 102 policy evaluations and
10,200 episode rollouts, including labeled historical context.
Compare KD + RL with adaptive-range QAT at the same additional online budget.
The data do not justify a general claim that distillation followed by RL
outperforms conventional QAT.

- FetchReach, 3 bits: PTQ 40.7%; QAT continuation (adaptive) 40.3%; KD 41.3%; KD + RL 32.3%.
- FetchReach, 4 bits: PTQ 88.7%; QAT continuation (adaptive) 96.3%; KD 92.0%; KD + RL 98.3%.
- FetchPush, 4 bits: PTQ 24.3%; QAT continuation (adaptive) 21.7%; KD 22.7%; KD + RL 26.7%.
- FetchPush, 5 bits: PTQ 86.7%; QAT continuation (adaptive) 91.0%; KD 83.7%; KD + RL 87.7%.

![Success versus precision](precision_success.png)

![Online development learning curves](learning_curves.png)

These are means over 3 teacher/training seeds, each evaluated on
100 identical held-out episodes. Full individual results,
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
Training inputs come from 20 complete teacher trajectories
(1000 transitions); validation is on separate trajectories.
BC uses 500 updates, batch 256, LR 0.0001.
Online arms use 1000 additional transitions and
0.2 SAC/HER updates per transition. Teacher pretraining steps
are retained per result row. Collection, validation and evaluation costs are separate
from additional RL steps; BC compute is additional to QAT continuation.
The learning-curve x axis measures online sample efficiency, not total end-to-end cost.

The primary paired control is `qat_adaptive`. Initial `qat_matched` rows are retained
as a frozen-activation-range ablation: its name predates discovery of the mismatch.
Both main online arms inherit teacher critics, temperature and critic optimizer state,
reset actor Adam, use new replay, and update normalization online. KD's learned
activation ranges differ from PTQ's initial ranges by design. No demonstration replay
is mixed into RL. This is SAC + HER continuation, not residual RL or RLPD.

## Distribution-matching diagnostic (development only)

- FetchReach seed 0, 3 bits: KL-weighted KD 50.0%; KL-weighted KD + RL 40.0%.
- FetchPush seed 0, 4 bits: KL-weighted KD 30.0%; KL-weighted KD + RL 20.0%.

KL weight 0.001 changed outcomes, with no consistent recovery across tasks. Only seed 0 was tested; these checkpoints were excluded from the frozen primary holdout. Raw KL values and action discrepancies are retained in the separate ablation results. Action-only BC can change log standard deviation through shared hidden layers; whether that causes RL instability remains untested.

## Historical artifact audit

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
use the new paired held-out seeds, with original training budgets.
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
- Three teacher seeds and 100 rollout episodes per seed limit precision. Short
  RL budgets cannot establish convergence or exclude improvement at larger budgets.
- Historical scratch/fine-tuning runs have different budgets. Total training cost
  includes teacher learning and offline supervision; there is no free initialization.
- CPU was available in the restricted execution context. No CUDA or paid compute was
  used. MPS is supported through shared device utilities but these pilots ran on CPU.
- Fake quantization runs with floating-point tensors. No integer-hardware latency,
  energy, or deployment-memory benefit was measured or claimed.

Training invocation peak process RSS: 413.2 MiB.
Generated run artifacts: 801.6 MiB.
Resource accounting is process high-water RSS and artifact bytes, not a whole-machine
memory trace. Invocation time is recorded per invocation and does not aggregate restarts.

## Reproduction

```sh
.venv/bin/python scripts/audit_research_artifacts.py
.venv/bin/python scripts/run_distillation.py --plan configs/distillation/smoke.json
.venv/bin/python scripts/run_distillation.py --plan configs/distillation/pilot.json
.venv/bin/python scripts/evaluate_distillation_holdout.py
.venv/bin/python scripts/evaluate_corrected_qat.py
.venv/bin/python scripts/report_distillation.py --results results/distillation_v1/heldout
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
```

Re-running the same plan validates provenance and resumes partial BC/RL states.
Use new output/results directories for changed plans, budgets, or ablations. Tensor
checkpoints/datasets live under `runs/distillation_v1` and are intentionally gitignored;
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

Held-out evaluation used the frozen manifest in `frozen_manifest.json`. No KL diagnostic checkpoint was selected for this evaluation.
