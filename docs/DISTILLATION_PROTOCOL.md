# Distillation protocol (registered before pilots)

Starting revision: 633d953, phase1-disturbance-eval. Existing artifacts are immutable.
The Phase 4 unsigned-grid sweeps supersede the earlier signed-grid references.

Question: does teacher-initialized quantized behavioral distillation improve over
matched PTQ and QAT continuation, and does SAC + HER recover further performance?
This is an initialization experiment, not compression to a smaller architecture.

## Fixed pilot

CPU, one torch thread, sequential runs. Reach bits 3/4; Push bits 4/5.
Teacher seed 0 for initial smoke, then teacher/training seeds 0,1,2 if feasible.
Use original teacher architecture, per-channel weights, unsigned post-ReLU inputs,
FP32 critics. Distillation starts from teacher weights and train-only calibration.
Teacher and normalizer are frozen throughout collection and distillation.
Collect 20 deterministic teacher episodes (1,000 transitions) per dataset split.
Collection seeds 7,000,000–7,000,019; validation 8,000,000–8,000,019.
Development rollout seeds 9,000,000–9,000,019. Reserved held-out seeds
10,000,000–10,000,099 must not be used for configuration selection.
Existing evaluations used other seeds; historical results are context, not paired tests.

BC: 500 updates, batch 256, Adam 1e-4; deterministic action MSE.
Optional ablation: coefficient 0.001 times teacher-to-student diagonal Gaussian KL
before tanh. The common invertible tanh preserves KL in exact arithmetic; extreme
log standard deviations can make it numerically unstable. Do not silently clip KL.
Report deterministic MSE and KL on separate validation trajectories before/after.
No best-checkpoint selection. Fixed final update. Save optimizer and minibatch RNG.

RL: 1,000 additional transitions (20 episodes), batch 256, 0.2 updates/step,
actor/critic LR 1e-4, alpha LR 0, no random-action warmup, replay capacity 200
whole episodes. Use existing SAC/HER, inherited teacher critics and temperature,
reset actor Adam after BC; inherited critic Adam is identical for matched QAT.
Normalizer updates online by the existing training convention. Quantizer ranges
adapt online. Save exact BC quantizer state at the handoff (do not recalibrate).
RL QAT control receives the same collection calibration and optimizer conventions.
Record teacher pretraining steps separately from collection steps, BC updates,
and additional RL transitions. QAT scratch historical budgets are not matched.

## Metrics and decisions

Primary: final-step task success. Secondary: episodic return, final goal distance
(m), validation action MSE, KL, wall time, environment transitions and BC updates.
Save per-episode paired outcomes and per-seed summaries. Episode bootstrap intervals
are descriptive conditional on a trained policy; they do not measure training-seed
uncertainty. Report all seed points; three seeds are too few for strong significance.
Do not interpret degenerate all-success bootstrap intervals as certainty.

First run tiny collection/BC/RL loading and resume tests. Stop on nonfinite loss or
gradients, contract failures, or changed provenance/configuration on resume.
No tuning on held-out episodes. Pilot failure is a result, not a reason to discard.
Expand to longer runs only if matched development pilots show useful recovery and
resource costs remain practical; otherwise report insufficient evidence and V1 gaps.
Do not launch paid compute. No speed/energy/integer-memory claims: fake quantization
executes in floating point. Record process peak RSS and artifact disk bytes; these
are resource costs of the experiment, not integer deployment benefits.

Seed correction before any pilot: the disturbance study reserves 4–5 million;
this study uses entirely new 7–10 million ranges to preserve that holdout.

## Control correction during development

Initial runner label `qat_matched` inherited frozen PTQ ranges; BC and KD+RL have
adaptive EMA ranges. Retain these results as a **frozen-range QAT ablation**, not
the main matched comparison. Before interpreting the full pilot, add
`qat_adaptive`: the identical calibrated PTQ actor with only frozen flags set false.
All other online budgets, teacher critics, actor optimizer reset, and seeds match
KD+RL. This correction was motivated by a code audit, not favorable outcomes.
Keep every initial row and checkpoint. The main comparison is KD+RL vs
`qat_adaptive`; BC optimization and its data collection remain additional costs.

## Bounded distribution-matching diagnostic

After the primary development pilot, run the pre-specified KL weight 0.001 only
on teacher seed 0 for Reach 3-bit and Push 4-bit. Match every other primary budget
and seed list. This checks whether distribution matching changes the particularly
fragile low-bit initialization; one seed cannot support a comparative claim.
Keep this in separate `distillation_kl_ablation` artifacts. No held-out access.

## Final fixed-budget held-out evaluation

After all primary three-seed development runs and the seed-0 KL diagnostic completed,
freeze all final primary checkpoints (FP32, PTQ, KD, KD+RL, adaptive QAT continuation,
and both historical QAT recipes) by SHA-256. Evaluate each once on seeds
10,000,000–10,000,099, using the existing fixed 500-BC-update/1,000-RL-step recipe.
Do not choose favorable checkpoints, extend training, tune, or switch the primary
loss based on held-out results. KL remains development-only. Historical QAT budgets
remain unequal and are labeled. Frozen manifests prohibit changed policies on resume.
Record and report the bounded-budget result whether positive or negative. Longer
training becomes a separate future study requiring new held-out seeds.

Agreement-metric correction: online normalization changes the effective policy.
For every checkpoint, normalize validation raw observations/goals with that policy's
own normalizer before comparing to the immutable teacher labels. Preserve earlier
teacher-normalized metrics as diagnostic columns, not the effective-policy metric.

## Historical checkpoint location correction (after primary holdout)

The top-level historical QAT checkpoints omit `relu_activation_grid`, so the loader
correctly treats them as legacy **signed-grid** policies. The unsigned-grid rerun
actors are under `runs/v2/`; their corrected CSVs had already replaced the saved
Phase 4 summaries. Arithmetic checks of those CSVs did not establish checkpoint
correspondence. Preserve all 78 primary/context evaluations and the immutable
primary manifest. Relabel top-level QAT in reports as legacy signed-grid context.
Freeze a separate manifest for the 24 relevant `runs/v2/` QAT actors and evaluate
them on the exact same held-out episode list as corrected-grid historical context.
No primary policy, loss, budget, configuration or checkpoint selection changes.
This is an artifact-provenance correction, not hyperparameter tuning. Report both
legacy and corrected evaluations; do not compare signed and unsigned grids as if
matched. All original v2 checkpoint hashes are preserved separately.
