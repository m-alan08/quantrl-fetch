# Low-precision inference protocol

No retraining. Sources are immutable FP32 seed-0 teachers plus corrected unsigned
QAT actors in runs/v2 (Reach 4-bit fine-tuned; Push 4/5-bit scratch). Top-level QAT
checkpoints are legacy signed-grid; do not substitute them for v2.

## Semantics and precision

Export only deterministic tanh(mean); the stochastic log-std head is not used for
control. Keep normalization in its original NumPy float64 implementation, followed
by float32 input, and save all statistics/clips with each deployment artifact.
Store source hashes. Input is normalized observation+goal; action remains [-1,1]^4.
Frozen quantization scales, ties-to-even rounding, clipping, weight granularity,
ReLU placement, bias precision and output tanh must be explicit.

Reference: eager PyTorch FP32 (including fake quantization for QAT). Fair additional
baseline: pre-bake frozen quantized weights, remove unused log-std outputs, and
export the identical activation-grid function. Compare optimizations against this
baseline as well as the research reference. TorchScript, ONNX, Core ML and MLX are
compiled runtimes; compilation overhead and graph optimization are reported.

Actual integer path: represent trained <=8-bit weight/activation grid values in INT8
containers, integer matrix multiply, INT32 accumulator, then FP32 scale/bias/ReLU/
tanh. Unsigned 8-bit activation ranges require an offset correction. This is INT8
arithmetic even when the operands occupy a 4/5-bit numerical grid, never INT4 ALU.

Packed 4-bit path: nibble/uint32 packed weights with stored scales. Distinguish a
load-time dequantization control from a fused packed-weight runtime kernel. MLX's
mixed float-activation/packed-weight operation does not prove INT4 multiply hardware.
Pad first-layer input widths to a group boundary with zeros, without changing the
original quantizer range or dot product. Native FP16 arithmetic/accumulation details
may be opaque to runtime APIs; state operand dtypes and avoid unverified ISA claims.
Do not silently replace the QAT grid with a backend's different PTQ scheme.

## Fixed measurements

CPU intra-op one thread; ONNX inter-op one. PyTorch inter-op stays at its default
(the exported serial MLPs use no fork/parallel branches); Metal/Core ML thread scheduling
is runtime-controlled. CPU and GPU host boundary costs are included in the default
API latency: float32 NumPy batch in, float32 NumPy action out, synchronized. Warmup
100 calls, 3 repetitions of 300 calls for batches 1/8/64, with randomized backend
order per repetition. Record raw per-call timings, median/P95/P99, throughput,
fresh-process startup+load+first action, runtime-load and first-action times separately.
Cold process tests: 3 separate invocations, include Python imports in startup timing;
OS file caches and persistent compiler caches are not forcibly flushed.
Also time normalization+inference separately from inference, and time env.step
separately in closed-loop evaluation. Exclude simulation from inference benchmarks.
Record artifact bytes, initializer/tensor bytes, loaded array bytes, process RSS before/
after load and peak RSS. RSS includes libraries, allocator caches and shared pages;
not a reliable isolated model footprint. Measure GPU active memory if exposed.
No energy estimates without a defensible measurement facility.

Calibration/parity inputs: reuse saved distillation validation raw observations and
goals, augmented with deterministic random and quantization boundary inputs. No
held-out rollout states are used for export, calibration or choosing configurations.
Exact exports target max action error <=1e-4 away from quantizer thresholds; report
errors at boundaries separately, since tiny accumulation differences can flip bins.
FP16 exports are approximations; fixed numerical checks and closed-loop outcomes
must be reported, not silently called exact. Nonfinite or out-of-range outputs fail.

Development closed-loop seeds 11,000,000–11,000,019. Freeze successful artifacts and
run one final evaluation on new held-out seeds 12,000,000–12,000,099. Previous study
held-out seeds remain untouched. No model/backend configuration tuning after freeze.
Only seed-0 trained actors are used; this is an engineering deployment comparison,
not a new multi-training-seed scientific superiority claim. Backend failures and
numerical incompatibilities remain in structured results.

## Resource and fairness limits

Sequential workers, no paid compute, no physical robot work. Capture hardware,
versions, thread environment, process memory, thermal state where available and
chronological timings. Do not force clock speeds or claim thermal equivalence.
Use multiple backend orders, show repeat variability. GPU synchronization and
host/device copies are mandatory. Small MLP overhead may dominate: storage-only
benefits or slowdowns are valid results. Reuse checkpoints and preserve originals.

## Additional faithful CPU packed-weight probe

Before held-out evaluation, a separate fixed plan `configs/deployment/ort4.json`
tests `MatMulNBits` on the same Reach/Push 4-bit actors, with same-runtime FP32 and
INT8 controls. Encode the existing symmetric -7..7 weights as 1..15 with implicit
zero point 8, repeat the original per-output scales across 32-element blocks, and
pad stored weight rows with zero-valued codes. Use original K, no new quantization,
and accuracy_level=0. Verify numerical parity before execution. This is packed W4 /
FP32 activation execution, not a claim about integer INT4 arithmetic or acceleration.
Do not overlap its timing workers with primary timing/evaluation or test jobs.

MLX FP32 uses `MLX_ENABLE_TF32=0`, because the installed MLX defaults to reduced
precision for float32 matrix multiplication. Keep initial default-TF32 diagnostic
results in probes.json. Core ML compression of FP32 sources is explicitly a new
weight-only PTQ recipe; it is never substituted for existing QAT checkpoints.
