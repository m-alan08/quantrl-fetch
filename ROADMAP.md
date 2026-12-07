# Roadmap

V1 scientific scope and local integration are complete on `release/v1-integration`.
Checked items indicate implemented and validated work, not remote publication or a
merge into main. Public integration, tagging and publication require approval.

## Phase 0: setup

- [x] Verify the machine (Apple Silicon, Python 3.12 pinned through uv, uv and gh available)
- [x] Pin dependencies in pyproject.toml with a uv lockfile
- [x] Verify FetchReach-v4 and FetchPush-v4 (and the Dense variants) run with the installed versions
- [x] Verify offscreen rendering with `render_mode="rgb_array"` on macOS
- [x] Full repository skeleton with stub modules
- [x] README written from scratch, docs/NOTES.md, this roadmap
- [x] CI running ruff and pytest on pull requests

## Phase 1: SAC and HER at fp32 on FetchReach

- [x] Environment factory and goal-conditioned observation normalizer
- [x] SAC from scratch (twin critics, Polyak targets, automatic entropy tuning, tanh-squashed Gaussian actor)
- [x] Episode replay buffer with HER future relabeling
- [x] Training loop that saves the resolved config, git commit, seed, and package versions
- [x] Deterministic evaluation with bootstrap confidence intervals
- [x] FetchReach reaches a success rate near 100 percent on 3 training seeds (measured: 1.00 on 100 evaluation episodes for each of seeds 0, 1, 2)
- [x] Rendered rollout video of the learned policy (`assets/fetch_reach_fp32.mp4` and `.gif`)
- [x] Bitwise reproducibility on CPU checked by a test and by rerunning seed 0

## Phase 2: FetchPush at fp32

- [x] Hyperparameters for FetchPush (`configs/fetch_push.json`)
- [x] Train 3 seeds and record how long training takes on this machine (success 0.98, 0.99, 0.98; about 1 hour 47 minutes of compute per seed with other jobs sharing the CPU)

## Phase 3: quantization module and PTQ

- [x] Symmetric uniform quantizer, per-tensor and per-channel weights, EMA activation ranges
- [x] Straight-through estimator and QuantLinear layer, actor builder for any bit width
- [x] Unit tests (integer grid, at most 2^bits values, STE gradients, PTQ at 32 bits equals fp32)
- [x] PTQ calibration on observations from the trained policy
- [x] PTQ evaluation of the Phase 1 policy at 8, 6, 5, 4, 3, 2 bits (3 seeds, plus weights-only, activations-only, and per-channel ablations)

## Phase 4: QAT and the full sweep

- [x] QAT fine-tuning from an fp32 checkpoint (starts exactly at the PTQ actor, plus an fp32 fine-tuning control)
- [x] QAT from scratch
- [x] Sweep over bit width and method, tidy CSV in results/ (FetchReach)
- [x] PTQ grid on FetchPush
- [x] QAT sweep on FetchPush (corrected-grid QAT scratch averages 98.7 percent at 5 bits)
- [x] Success rate versus bit width plot with one line per method and shaded intervals
- [x] Side-by-side video of an fp32 policy and a low-bit policy

## Phase 5: post-training

- [x] Expert dataset from the fp32 policy
- [x] Behavior cloning student with a quantized actor
- [x] Registered SAC/HER continuation protocol (supersedes the earlier residual-RL suggestion)
- [x] Measure whether post-training recovers low-bit performance

## Phase 6: final write-up

- [x] README with results table, charts, embedded clips, reproduction steps, limitations, and citations


### Phase 5 local research branch progress

The completed distillation study implements teacher dataset
collection, quantized behavioral distillation, exact checkpoint/resume, and SAC +
HER continuation (chosen in response to the V1 experiment request, superseding the
earlier residual-RL suggestion). Three-seed development pilots target Reach 3/4
bits and Push 4/5 bits. See `docs/DISTILLATION_PROTOCOL.md` and
`results/distillation_v1/REPORT.md`. This work is included in the local V1 integration.
The frozen evaluation completed 7,800 initial held-out episodes plus 2,400
corrected-grid historical QAT context episodes; see
`results/distillation_v1/heldout/REPORT.md`. Longer-budget convergence is not established. Public merge/release approval remains pending.


### Local deployment execution study

The completed deployment study exports existing actors without retraining and tests
actual INT8 matrix products, FP16 graphs, packed 4-bit ONNX/MLX kernels, and Core ML
compression. The study records batch-1/8/64 timings, cold process costs, footprints,
parity, and 6,900 held-out closed-loop episodes. See
`results/deployment_report/REPORT.md`. Low-bit storage helps; a consistent batch-1
latency benefit over optimized FP32 CPU inference is not established. Local validation and handoff are complete; publication approval remains pending; physical robot deployment remains a separate V2 objective.

## V1 release preparation

- [x] Verified recovery copy and artifact checksums
- [x] Completed research ancestry integrated without divergent changes
- [x] Scientific arithmetic, provenance, precision and independence audited
- [x] Consolidated reports, figures, media and reproducibility package
- [x] Integrated tests, attribution scan and local-only trailer safeguard
- [ ] User approval for publication, artifact hosting and public integration

See `docs/v1/RELEASE_CHECKLIST.md`. No V2 work has begun.
