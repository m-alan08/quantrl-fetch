# Low-precision robotic control

An empirical investigation of how numerical precision, training methodology and
execution backends affect reinforcement-learned robotic policies. SAC with hindsight
experience replay controls simulated FetchReach and FetchPush robots; the study
compares PTQ, QAT, teacher-initialized distillation, RL post-training and actual
low-precision deployment of the resulting small actor networks.

**V1 scientific scope is complete.** [Release v1.0.0](https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0)
provides the reports and representative artifacts. No physical robot deployment or energy-saving claim is made.

[Read the standalone interactive research report](results/v1_release/REPORT.html) ·
[Markdown report](results/v1_release/REPORT.md) ·
[Reproduction guide](docs/v1/REPRODUCIBILITY.md) ·
[Validation and limitations](results/v1_release/VALIDATION.md)

## What the evidence says

- **QAT recovers task performance, with different limits by task.** In the corrected
  three-seed Phase 4 comparison, FetchReach W4A4 improves from 88.0% under PTQ to
  100% after fine-tuning. FetchPush W5A5 scratch achieves 98.7% versus PTQ 86.7%.
  These training budgets differ; they are not equal-compute superiority claims.
- **Distillation and RL continuation are mixed.** In the separate held-out study,
  Reach W4A4 KD+RL reaches 98.3% versus adaptive QAT continuation 96.3%; Reach W3A3
  falls to 32.3% versus QAT 40.3%. Push results do not establish consistent gains.
  Offline BC compute is additional to the matched 1,000 online transitions.
- **Compressed storage is useful without dependable acceleration.** ONNX INT8
  packages shrink 3.59–3.69× and packed W4 5.24–5.73× versus slim same-runtime FP32.
  Batch-1 latency does not reliably improve over optimized ONNX FP32 on Apple M5.
  INT8 adds conversions and less-fused graph operations; batch size changes the
  trade-off. ONNX packed W4 dequantizes for FP32 computation during execution.
- **Exports need task validation. Core ML W4 Push falls from 100% to 87% success.**
  Its 6.80× package compression does not make it a task-preserving replacement.
  Faithful grid-preserving integer/packed exports generally track their sources;
  FP16 and new PTQ variants can change actions and trajectories.

These findings describe small SAC MLPs and the tested synchronous host boundary.
They are not claims about large networks, embedded integer accelerators, Neural
Engine execution or fully device-resident multi-robot control.

![PTQ and QAT across precision and tasks](results/v1_release/figures/precision_methods.png)

Three training seeds, 100 evaluation episodes per policy. Bands are descriptive
seed-bootstrap intervals; the report labels unequal budgets and historical grids.

![Distillation and RL post-training](results/v1_release/figures/distillation_methods.png)

The later held-out comparison uses different evaluation seeds. Individual seed points
and descriptive bootstrap intervals are shown; three training seeds do not support
strong significance claims.

## Research pipeline

```text
Goal observations → saved normalization → SAC/HER actor → bounded action
                         ↓
Frozen teacher → separate train/validation trajectories → PTQ / KD
                         ↓
        QAT continuation / KD + SAC-HER continuation
                         ↓
     Frozen held-out evaluation → export/parity → runtime benchmarks
```

Reach actor: 13→256→256→4. Push: 28→256→256→256→4. Evaluation uses deterministic
tanh(mean), original clipping/normalization and action scaling. Weight grids are
per-output-channel; corrected QAT uses unsigned post-ReLU activations. Critics stay
FP32. Older signed-grid checkpoints are retained and labeled historical.

Fake quantization tests numerical robustness in floating point. It is distinct from
weight storage bits, activation operands, arithmetic, accumulation, runtime
dequantization, serialized package size, runtime memory and measured latency.
INT8 exports use integer dot products with INT32 accumulation and floating-point
scale/bias/nonlinear operations. Packed W4 is not proof of native INT4 arithmetic.
Process RSS includes libraries/caches; smaller files do not prove proportional RAM
savings. See the [backend audit](docs/DEPLOYMENT_BACKENDS.md).

## Demonstrations

- [Matched Reach teacher and KD](assets/v1/reach_distillation.mp4): first held-out seed.
- [Matched Push QAT4 reference and ONNX W4](assets/v1/push_integer_export.mp4): first
  deployment held-out seed; both fail, faithfully illustrating source limitations.
- [Core ML W4 Push failure](assets/v1/push_compression_failure.mp4): lowest recorded
  failing seed, deliberately selected and labeled as a failure illustration.
- Historical [Reach PTQ4 versus QAT4](assets/fetch_reach_ptq4_vs_qat4.mp4) and
  [Push PTQ5 versus QAT scratch5](assets/fetch_push_ptq5_vs_qat_scratch5.mp4).

The standalone HTML embeds all five clips. Selection rules are recorded in the
[media manifest](assets/v1/media_manifest.json). Six new illustrative trajectories
are excluded from the experimental episode totals.

## Installation and quick verification

Use Python 3.12 and the locked dependencies:

```sh
uv sync --locked --python 3.12
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest tests/test_v1_release.py tests/test_deployment_analysis.py -q
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/python scripts/report_v1.py
```

These commands verify public results and regenerate the consolidated report without
training or executing policies. A lightweight gate is not a full experimental
reproduction. For optional export runtimes, use `uv sync --locked --group deployment`.
Mac-specific packages are platform marked; deployment ORT requires Python ≥3.11.

Full artifact verification and frozen-policy smoke checks require separately supplied
checkpoint/dataset/export assets. The [artifact manifest](results/v1_release/artifact_manifest.json)
and [representative package manifest](results/v1_release/representative_bundle.json)
record exact paths, sizes and SHA-256 hashes. These binaries remain outside Git and
are distributed through the [v1.0.0 release](https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0).
Run `.venv/bin/python scripts/download_v1_artifacts.py` after installing the deployment
group, then follow the representative smoke-check commands in the reproduction guide.
See [reproduction workflows](docs/v1/REPRODUCIBILITY.md) for platform constraints,
commands, expected formats/tolerances, full training, deployment timing and release gates.

## Experimental structure and limitations

Distillation records 10,200 held-out rollouts across three training seeds; deployment
records 6,900 across seed-0 actors. These 17,100 rollouts reuse only **400 distinct
(task, environment seed) identifiers** across policies and backends. They are not
17,100 independent scenarios, and identifier uniqueness itself does not establish
statistical independence. Timing comprises 168,300 calls, separate from MuJoCo steps.

Short continuation budgets, only three training seeds, historical budget/grid changes,
repeated seeds, opaque backend internals and uncontrolled OS/thermal variation limit
generality. No causal timing breakdown, system-memory improvement, energy saving or
physical robot result is established. V2 hardware work is out of scope.

## Repository and supporting evidence

- `src/quantrl/`: SAC/HER, quantization, distillation, checkpoints and deployment.
- `configs/`, `scripts/`: fixed plans, training/evaluation/export and report commands.
- `tests/`, `.github/workflows/`: contracts, resume/parity regressions and CI definitions.
- `results/v1_release/`: consolidated report, machine-readable results, audit and figures.
- [Distillation held-out report](results/distillation_v1/heldout/REPORT.html) and
  [deployment report](results/deployment_report/REPORT.html): preserved detailed studies.
- [Historical research notes](docs/RESEARCH_HISTORY.md): prior stages, budgets,
  disturbance/detector studies and original figures; historical claims are qualified.
- `runs/`: ignored original checkpoints, datasets and exports; preserve and package
  separately. Raw results are retained in Git rather than deleted for presentation.

[Release checklist](docs/v1/RELEASE_CHECKLIST.md) ·
[Draft release notes](docs/v1/RELEASE_NOTES.md) ·
[Technical portfolio description](docs/v1/PORTFOLIO.md) · [MIT license](LICENSE)

Methodological foundations: [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html),
[HER](https://arxiv.org/abs/1707.01495) and
[integer quantization](https://arxiv.org/abs/1712.05877). This project evaluates these
ideas empirically; it does not claim a new state-of-the-art learning algorithm.
