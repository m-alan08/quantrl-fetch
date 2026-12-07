# Technical portfolio materials

## Website description

Investigated how numerical precision and training methodology affect reinforcement-
learned robotic control in simulated FetchReach and FetchPush. Built SAC/HER policies
and compared post-training quantization, QAT, teacher-initialized distillation and
bounded RL continuation. QAT recovered low-bit task performance in task-dependent
settings, while distillation + RL gave mixed results. Actual ONNX/MLX/Core ML exports
showed that smaller models do not guarantee faster single-robot inference: ONNX
INT8/W4 substantially reduced serialized storage, but neither provided dependable
batch-1 acceleration over optimized ONNX FP32 on Apple M5. Verified that the ONNX
packed W4 route dequantizes into FP32 computation and documented a Core ML W4 Push
success regression. The project emphasizes matched controls, preserved artifacts,
transparent negative results and reproducibility; no physical robot deployment is claimed.

## Short project description

Empirical study of low-precision SAC/HER robotic policies: PTQ/QAT, quantized
distillation, RL continuation and real deployment backends, with task-dependent
accuracy recovery, mixed distillation outcomes and storage gains without reliable
batch-1 acceleration.

## Resume bullets

- Evaluated PTQ, QAT and teacher-initialized distillation with SAC/HER continuation
  for simulated robotic control, documenting task-dependent quantization limits and
  mixed improvements across three training seeds.
- Implemented and validated integer/packed-weight policy exports; measured ONNX
  package reductions of 3.59–3.69× (INT8) and 5.24–5.73× (W4) while showing no
  dependable batch-1 advantage over optimized FP32 on Apple M5.
- Audited frozen checkpoint provenance, paired rollout structure and backend arithmetic;
  distinguished compressed storage from runtime precision, memory and task fidelity.

## Short abstract

How do precision, training and execution affect small robotic control policies?
This empirical study compares PTQ, QAT, teacher-initialized distillation and bounded
SAC/HER continuation on FetchReach and FetchPush, then evaluates actual deployment
backends. QAT recovers low-bit performance in task-dependent settings; distillation
and RL continuation yield mixed results. ONNX integer and packed-weight exports
reduce serialized storage substantially, but do not reliably accelerate batch-1
inference over optimized FP32 on Apple M5. Packed ONNX W4 dequantizes for FP32
computation, and one Core ML W4 compression path reduces Push success from 100%
to 87%. Preserved raw artifacts and explicit statistical limitations support the
conclusion that numerical robustness, file size and execution efficiency must be
evaluated separately.

## Suggested website figures and media

Use `results/v1_release/figures/precision_methods.png` for the main training result,
`distillation_methods.png` for the mixed finding, and `batch1_latency.png` alongside
`serialized_footprint.png` for the storage/latency distinction. Keep figure captions,
three-seed qualifications and unequal-budget caveats. SVG originals support export.

Use `assets/v1/reach_distillation.mp4` for a fixed teacher/KD comparison and
`push_compression_failure.mp4` for the labeled Core ML regression. The Push ONNX W4
clip shows both source and export failing; retain that outcome rather than selecting
only successes. Historical PTQ/QAT clips remain explicitly historical. Exact selection
rules and source paths are in `assets/v1/media_manifest.json`.

These materials are prepared for review only. No personal website has been modified.
