# Deployment backend audit

Measured machine: Apple M5, arm64 macOS 26.5, 16 GiB unified memory. Versions and
all raw results are in `results/deployment/metadata.json`. No CUDA was used.

## Completed-stage findings

Optimized ONNX CPU FP32 is the measured batch-1 latency default. ONNX INT8 adds
conversions and less-fused graph work; its small gains reverse between timing groups.
The installed ORT 1.32.0 packed W4 accuracy_level=0 path dequantizes at execution:
FP32 FMA at B1 and tiled FP32 SGEMM at B64, verified by matching source and local
stack samples. This is compressed weight storage, not native INT4 integer arithmetic.

**Core ML W4 Push degrades from 100% to 87% success on 100 paired held-out seeds.**
Mean final error rises from 0.02190 m to 0.04257 m. Its 6.80× package compression
is a storage benefit, not evidence of task preservation, reduced process memory,
or dependable latency improvement. This new PTQ recipe is unsuitable as a
transparent replacement. See [stage handoff](DEPLOYMENT_HANDOFF.md).

Serialized package bytes, encoded weight bytes, retained tensor payload, process
RSS, executed arithmetic and synchronized call latency are separate quantities.
Runtime allocator/prepacking residency is opaque; RSS includes libraries and caches.
No proportional system-memory benefit follows from compressed model files.

## Actor contract

Reach: 13 -> 256 -> 256 -> 4 deterministic outputs. Push: 28 -> 256 -> 256 ->
256 -> 4. These exports discard the unused log-standard-deviation output rows;
original actors return both mean and log-std. Linear biases and tanh are FP32 in
faithful exports; ReLU activations are quantized at the next linear's input.
Observation/goal normalization remains the original float64 NumPy implementation,
with identical clipping and statistics before float32 actor input. Four actions
remain in [-1,1]; the environments ignore the fourth gripper output.

Existing QAT grids are symmetric signed weights with 2^b-1 levels, symmetric first
inputs, unsigned post-ReLU inputs, per-output weight scales and frozen activation
scales. Integer-container exports preserve those exact levels and thresholds.
They do not use dynamic calibration or replace the scheme with full-range INT8 PTQ.

## Supported implementations

- PyTorch: FP32 eager reference; slim eager FP32/FP16; frozen TorchScript FP32;
  CPU `_int_mm` with INT8 operands, INT32 accumulators, and FP32 scale/bias/nonlinear
  operations. Actual operator is verified in profiler output. `_int_mm` is private;
  export rejects FP32 sources instead of inventing integer calibration.
- ONNX Runtime CPU: FP32 and FP16 model graphs, explicit MatMulInteger graph for
  trained <=8-bit grids, and packed MatMulNBits for 4-bit actors. CPU provider and
  one intra/inter-op thread are enforced. FP16 graphs show FP32 FusedGemm execution
  and conversion Casts in measured profiles; never call this native FP16 speedup.
- MLX Metal: FP32 with MLX_ENABLE_TF32=0, FP16 approximation, and grid-preserving
  4-bit packed uint32 weights consumed by quantized_matmul. Original per-output
  scales repeat over 64-value groups. Padded input columns are zero; padded weight
  codes represent zero. These are mixed weight/activation kernels, not demonstrated
  INT4 integer multiply instructions. MX evaluation and NumPy conversion synchronize.
- Core ML: FP32/FP16 ML Program conversion and fixed batch size 1, CPU_ONLY. The
  graph preserves Round/Clip quantizer semantics in FP32. Core ML FP16 is an
  approximation near thresholds. A separate Core ML INT4 weight compressor is
  tested only on FP32 teachers as explicit new weight-only PTQ: its affine scheme
  is not the QAT scheme and runtime computation remains floating point. No Neural
  Engine execution/INT8 activation-quantization claim is made. Core ML's scheduling
  and accumulation internals are opaque. The converter warns that torch 2.14.1
  exceeds its tested torch version; successful parity/load tests are the evidence.
- Storage-only control: nibble-packed 4-bit weights are unpacked once into resident
  FP32 matrices at load time. Storage reduction is real; runtime low-bit arithmetic
  is absent. Report loaded arrays and process memory separately.

## Incompatibilities and limits

INT4 values stored in INT8 containers execute the INT8 path. Five-bit trained
weights cannot be silently put into four bits: packed4 export rejects them.
Uninitialized activation scales and >8-bit integer exports are rejected. The
research signed-grid legacy checkpoint layout is distinct from the corrected
unsigned checkpoints under runs/v2; all exported sources are hashed and explicit.

Core ML's general-purpose INT4 compressor does not faithfully encode this QAT
scheme; it is a separate measured recipe. Native Core ML quantized activations
and Neural Engine partitioning would require another validated deployment path.
No support or acceleration is inferred from model-file dtype alone.

A GPU-only deployment can avoid host transfers, but this benchmark intentionally
models a single robot's synchronous NumPy observation/action boundary. We did not
claim the same conclusion for GPU-resident batched control or embedded integer
accelerators. No SO-101 or SO-102 physical deployment is attempted.

TorchScript is deprecated in the installed torch version; its working export is a
compiled baseline, not a future compatibility guarantee. FP16 may change bins and
closed-loop trajectories. No compilation or conversion failure is hidden: failures
are recorded in results roots. No original checkpoint is rewritten.

## Primary sources

- https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#commicrosoftmatmulnbits
- https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html
- https://ml-explore.github.io/mlx/build/html/usage/environment_variables.html
- https://apple.github.io/coremltools/source/coremltools.optimize.coreml.quantization.html
