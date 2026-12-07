# Roadmap

Each phase lands on main through its own pull requests. A box is checked only after the work is merged and, where it involves numbers, after those numbers come from a real run.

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
- [x] QAT sweep on FetchPush (QAT from scratch keeps 96 percent at 5 bits)
- [x] Success rate versus bit width plot with one line per method and shaded intervals
- [x] Side-by-side video of an fp32 policy and a low-bit policy

## Phase 5: post-training

- [ ] Expert dataset from the fp32 policy
- [ ] Behavior cloning student with a quantized actor
- [ ] Choose and document an online post-training method here before implementing it (residual RL first, RLPD if time allows)
- [ ] Measure whether post-training recovers low-bit performance

## Phase 6: final write-up

- [ ] README with results table, charts, embedded clips, reproduction steps, limitations, and citations


### Phase 5 local research branch progress

The local `codex/distillation-post-training` branch implements teacher dataset
collection, quantized behavioral distillation, exact checkpoint/resume, and SAC +
HER continuation (chosen in response to the V1 experiment request, superseding the
earlier residual-RL suggestion). Three-seed development pilots target Reach 3/4
bits and Push 4/5 bits. See `docs/DISTILLATION_PROTOCOL.md` and
`results/distillation_v1/REPORT.md`. Boxes above remain merge/release gates.
The frozen evaluation completed 7,800 initial held-out episodes plus 2,400
corrected-grid historical QAT context episodes; see
`results/distillation_v1/heldout/REPORT.md`. Longer-budget convergence claims,
code review, merge approval and final V1 release remain open.


### Local deployment execution study

`codex/low-precision-inference` exports existing actors without retraining and tests
actual INT8 matrix products, FP16 graphs, packed 4-bit ONNX/MLX kernels, and Core ML
compression. The study records batch-1/8/64 timings, cold process costs, footprints,
parity, and 6,900 held-out closed-loop episodes. See
`results/deployment_report/REPORT.md`. Low-bit storage helps; a consistent batch-1
latency benefit over optimized FP32 CPU inference is not established. Final review
and merge remain open; physical robot deployment remains a separate V2 objective.
