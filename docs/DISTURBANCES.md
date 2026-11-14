# Disturbance evaluation (research Phase 1)

This framework evaluates the frozen fp32 SAC + HER policies under controlled disturbances. It does not train anything. The code is in `src/quantrl/disturbances/`, the runner is `scripts/run_disturbance_eval.py`, and the configs are in `configs/disturbances/`. Training, the existing evaluation, HER, the reward, the Q-target clipping, and the checkpoints are unchanged.

## What the controller sees and what the metrics use

| Signal | Controller (policy input) | Metrics |
| --- | --- | --- |
| `observation` | Simulator value, plus observation noise when active | Not used |
| `desired_goal` | The goal active in the simulator (the new goal from the shift step on); noise only if `fields` includes `desired_goal` | `env.unwrapped.goal` at each state, ground truth |
| `achieved_goal` | Not used by the policy | Simulator value returned by `env.step`, ground truth |
| Success | Not used | `info["is_success"]` after each step, checked at every step against `‖achieved − active goal‖ < 0.05` |
| Reward | Not used | Sparse −1/0 from the environment, checked to equal −(not success) |

The policy is the deterministic actor output `tanh(mean)`, the same as the existing evaluation. Its normalizer is a deep copy wrapped in `FrozenNormalizer`: `update` raises, and the statistics, the actor parameters, and the checkpoint file's SHA-256 are checked as unchanged after every run. A test confirms that an undisturbed rollout reproduces `quantrl.eval.evaluate.run_episode` exactly (success, return, final distance).

## Indexing

- State 0 is the observation after `reset`; state k (1 to 50) is the observation after env step k.
- A disturbance with `onset = o` first affects the decision taken at state o, which is env step o + 1.
- `duration = d` affects decisions o to o + d − 1. `null` means until the episode ends.
- The 50-step horizon is kept. The rollout raises if the episode terminates or truncates at any other step.

## Perturbations

| Type | Severity | Effect while active |
| --- | --- | --- |
| `action_scale` | s in (0, 1] | executed = (1 − s) · command (all 4 dims; the gripper dim is ignored because Fetch Reach and Push block the gripper) |
| `action_noise` | σ > 0 (action units; 1.0 = full range, 5 cm of mocap motion) | command + σ·ε |
| `action_delay` | k ≥ 1 steps | executed = base command from decision t − k (zeros before the episode starts) |
| `observation_noise` | σ > 0 (raw units: metres for positions) | controller's copy of `fields` + σ·ε |
| `goal_shift` | minimum displacement in metres | At decision `onset`, the goal is replaced by a draw from the environment's own `_sample_goal()`, redrawn until it lies at least σ from the current goal (rejection sampling, at most `max_attempts` draws). Persistent; `duration` must be null. |

- Action perturbations are applied in a fixed order, delay → scale → noise, and then clipped to [−1, 1]. The commanded (base), pre-clip, and executed actions are all logged.
- The environment would also clip, so clipping here first makes the logged executed action the one actually applied.

## Randomness

- Episode seeds are shared by every condition (paired design).
- Each perturbation has its own generator from `SeedSequence(perturbation_seed, spawn_key=(episode_seed, type id, position))`. Noise is drawn at every step, active or not, so:
  - the draws do not depend on onset or duration, or on which other perturbations are present (tested);
  - the same standardized noise is reused across severities (common random numbers), so severity comparisons are paired.
- A goal shift samples with its own generator by temporarily swapping the environment's `_np_random` and restoring it. The environment's random stream is not advanced (tested).

Seed ranges:

| Range | Use |
| --- | --- |
| 1,000,000+ | existing training-time and final evaluation |
| 2,000,000+ | PTQ/QAT calibration |
| 3,000,000 to 3,999,999 | disturbance pilots (`stage: "pilot"`) |
| 4,000,000 to 4,999,999 | reserved for held-out disturbance evaluation (`stage: "heldout"`); the config validator rejects pilot seeds here |

## Effect verification

Every perturbation records, per decision, whether it was active and whether it changed its signal. The rollout raises `PerturbationEffectError` in three cases:
- a perturbation changed its signal outside its window;
- an active perturbation never changed its signal;
- a goal shift moved the goal less than its severity.

## Episode metrics (definitions)

- **Final success:** success after step 50. This is the existing evaluation's definition and is unchanged.
- **First success step:** the first k in 1 to 50 with success against the goal active at state k.
- **Recovery** (for any condition with an onset o):
  - Recovered: there is a first state k > o with success against the goal active at k (for a goal shift, the new goal).
  - Recovery time: k − o env steps.
  - Episodes with no such state are right-censored at 50 − o steps. They get no recovery time, and the summary's time-to-recovery median is the Kaplan–Meier median (empty when more than half are censored).
- **`success_at_onset`:** whether the robot was already within 5 cm of the goal active right after onset. When true, recovery is trivial (for example the FetchPush episodes whose block starts at the goal); filter on it when that matters.
- **Goal shifts:** success against the old goal never counts. `success_at_old_goal_after_shift` records it for diagnosis only, and `distance_to_original_goal` is logged at every state.

**Alternatives not chosen** (reversible, documented so they can be revisited):
- Recovery counted only after a transient disturbance ends. This version counts from onset; the per-step `active_*` columns let it be recomputed.
- Recovery requiring sustained success to the end of the episode. This is available as final success.
- Observation noise in normalized units (σ × the normalizer's std per dimension). This version uses raw units; see the caveat below.

## Outputs (written outside the repository, default `~/quantrl-experiments/<name>/`)

| File | Contents |
| --- | --- |
| `metadata.json` | resolved config, git commit and dirty flag, package versions, checkpoint SHA-256 and normalizer hash, seeds, timings |
| `episodes.csv` | one row per episode (all fields above, plus original and shifted goals, clipped-action fraction, mean action deviation, mean observation error) |
| `trajectories.csv.gz` | one row per state: ground-truth achieved and active goal, distance, distance to the original goal, base, pre-clip and executed actions, reward, success, observation error, and which perturbations were active |
| `summary.csv` | per task × condition: success rate with bootstrap CI, mean and median final distance, ever-success rate, median first-success step, recovery rate, censored count, KM median recovery time, success-at-onset count, and paired successes lost or gained against the undisturbed run on the same seeds |
| `success_by_severity.png`, `distance_trajectories.png` | plots |

## Pilot (exploratory, not evidence)

```bash
uv run python scripts/run_disturbance_eval.py --config configs/disturbances/pilot.json
```

Setup:
- 20 episodes per condition (seeds 3,000,000 to 3,000,019), seed-0 fp32 policy per task, perturbation seed 20261114.
- 25 conditions per task, with severity grids fixed before running.
- Runs on CPU in about 30 s. Output is about 6 MB, mostly the compressed trajectories.

The compact summary is copied to `results/phase1_disturbance_pilot_summary.csv`.

Caveats:
- With 20 episodes, a 95% interval on a success rate is about ±20 points. Only one training seed per task was used.
- **Observation noise in raw units is dominated by near-constant dimensions.** Several observation entries (gripper finger state and velocities) have a normalizer std at the 0.01 floor, so 5 mm of raw noise is 0.5 normalized std there, far outside anything seen in training. A one-off diagnostic (not part of the framework) on the same seeds:
  - noise on gripper and object positions only: Reach 100% at 0.005 m and 90% at 0.02 m; Push 100% and 95%;
  - noise on the other dimensions only: Reach 80% and 35%; Push 80% and 5%.
  - The pilot's observation-noise rows therefore measure sensitivity to out-of-distribution noise on non-position channels more than to position-sensing error.
- **FetchReach goal shifts give identical numbers for every onset.** The new goal is drawn per episode seed (common random numbers), and the arm is already parked at the goal by step 10, so the post-shift trajectory does not depend on when the shift happens.
