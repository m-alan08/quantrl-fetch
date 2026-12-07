# Actual low-precision robotic-policy inference on Apple M5

## Evidence and conclusion

No policies were retrained. This report contains 69 exported runtime/source
pairs, 168,300 timed inference calls across all batches, and
6,900 held-out closed-loop episodes. Batch size 1 is the primary metric.
Runtime effects and precision effects must be separated: a fast ONNX integer policy
versus eager PyTorch is not proof that integer arithmetic caused the speedup.
Use the same-runtime FP32 ratio in benchmark_summary.csv for that comparison.
Packed storage can reduce model bytes while host overhead and dequantization erase
latency benefits; GPU transfer/synchronization can dominate these small MLPs.
No INT4 ALU, Neural Engine, energy or physical-robot claim is made.

- reach_fp32: torch_fp32 11.2 µs; ort_fp32 7.2 µs.
- reach_qat4: torch_fp32 21.2 µs; torch_int8 50.0 µs; ort_fp32 8.2 µs; ort_int8 8.8 µs; mlx_packed4 224.0 µs; ort_packed4 12.4 µs.
- push_fp32: torch_fp32 15.0 µs; ort_fp32 8.6 µs.
- push_qat4: torch_fp32 28.8 µs; torch_int8 86.4 µs; ort_fp32 10.9 µs; ort_int8 11.5 µs; mlx_packed4 248.8 µs; ort_packed4 19.8 µs.
- push_qat5: torch_fp32 29.3 µs; torch_int8 83.8 µs; ort_fp32 10.2 µs; ort_int8 12.4 µs.
- reach_qat8: torch_fp32 21.9 µs; torch_int8 56.5 µs; ort_int8 9.5 µs.
- push_qat8: torch_fp32 28.5 µs; torch_int8 91.2 µs; ort_int8 13.1 µs.

## Does quantization help in practice?

- reach_qat4, ort_int8: 3.59x smaller serialized deployment; 1.11x batch-1 median speed ratio versus paired ONNX FP32 (8.29 vs 9.17 µs). Normalization + inference: 14.71 vs 16.96 µs.
- reach_qat4, ort_packed4: 5.24x smaller serialized deployment; 0.74x batch-1 median speed ratio versus paired ONNX FP32 (12.42 vs 9.17 µs). Normalization + inference: 18.62 vs 16.96 µs.
- push_qat4, ort_int8: 3.69x smaller serialized deployment; 1.05x batch-1 median speed ratio versus paired ONNX FP32 (11.04 vs 11.54 µs). Normalization + inference: 17.00 vs 19.42 µs.
- push_qat4, ort_packed4: 5.73x smaller serialized deployment; 0.58x batch-1 median speed ratio versus paired ONNX FP32 (19.83 vs 11.54 µs). Normalization + inference: 26.04 vs 19.42 µs.

Speed ratios above 1 mean lower measured median latency; below 1 mean a slowdown.
The supplemental INT8 gains are not reproduced by the primary timing group: its
INT8 calls were slightly slower than its FP32 controls on both 4-bit actors. This
ordering reversal is direct evidence against claiming a reliable small speedup.
Different randomized process rounds on an interactive Mac remain sensitive to OS
load, frequency and temperature. Packed INT4 primarily helps file/tensor
storage here. A fast runtime matters more than lowering weight bits for batch 1.
A GPU packed-weight gain against its own float baseline does not make it faster
than the optimized CPU path. End-to-end preprocessing further reduces practical
latency differences. Model weights are small relative to 16 GiB unified memory and
runtime-library RSS, so storage savings alone do not establish a system-memory benefit.
No confidence/significance claim is made from three timing repetitions.
For the tested single-robot host boundary, the practical recommendation is the
small, optimized ONNX CPU FP32 export when latency is the priority. INT8 and packed
INT4 are useful storage options with preserved policy behavior, but this study does
not demonstrate a dependable low-bit latency benefit on M5. This conclusion does
not extend to GPU-resident batches or an integer-only embedded deployment target.

![Precision versus latency](precision_latency.png)

## Exactly what executes

- `torch_reference`: unchanged research FP32/fake-quantization actor. Its training
  checkpoint includes critics/optimizers; its file size and cold load are not a fair
  deployment-size baseline. `torch_fp32` is the slim, pre-baked fair eager baseline.
- `torch_fp32`, `torchscript_fp32`, `ort_fp32`, `coreml_fp32`, `mlx_fp32`:
  pre-baked weights, original FP32 activation-grid operations, ReLU and tanh(mean).
  The unused stochastic log-std outputs are removed uniformly from exports.
  Reference actors keep them. MLX uses full float32 matmul with TF32 disabled.
- `torch_int8`, `ort_int8`: original trained 4/5/8-bit numerical grids are represented
  in INT8 containers. Integer dot products accumulate to INT32; scaling, FP32 bias,
  ReLU and tanh use floating point. A 4-bit source here still executes INT8, not INT4.
  Torch's unsigned-eight-bit offset correction uses an INT64 sum buffer in this
  implementation, after the INT32 dot; ONNX correction is INT32. Other elementwise
  precision remains as stated. Runtime traces prove the selected primitive, not a
  particular ISA instruction. PyTorch `_int_mm` is a private API with portability risk.
- `mlx_packed4`: packed uint32 nibble weights, repeated original per-output scales,
  affine offset -7*scale and zero padding to 64-element groups. Metal consumes packed
  weights via quantized_matmul with FP32 activations. No alternate PTQ recipe is used.
- `ort_packed4`: original 4-bit weights in 32-element packed blocks; original K,
  zero point 8, identical per-output scales repeated across blocks. MatMulNBits
  accuracy_level=0 uses FP32 activations. No native INT4 integer arithmetic is asserted.
  Internal unpacking/prepacking buffers are implementation-dependent and not measured
  in isolation; the graph's packed representation alone does not prove an ISA mode.
- `packed4_load_fp32`: compressed storage unpacked to full FP32 at load, then ordinary
  FP32 inference. It demonstrates storage savings without low-precision arithmetic.
- FP16 exports store half-precision parameters/operand graphs. Accumulation and
  internal promotions are runtime-dependent. ORT optimized graph initializer types
  and kernel events are in kernel_evidence.json. Do not infer execution precision
  solely from graph input types. In these measured CPU profiles, ORT FP16
  FusedGemm calls expose FLOAT (FP32) inputs/outputs and precision-conversion Casts;
  this is not evidence of native FP16 matmul acceleration. Core ML uses CPU_ONLY; placement and CPU thread
  scheduling are controlled by Core ML, with no Neural Engine acceleration claim.
- `coreml_w4` is explicitly **new Core ML weight-only PTQ of the FP32 teacher**, with
  floating-point runtime computation. It does not preserve the QAT scheme and is
  never substituted for the trained 4-bit actor. Its errors and failures are retained.

18 exports exceed the fixed 1e-4 maximum representative action-error
check. They remain labeled approximations, not numerically faithful replacements.
FP16 arithmetic can cross discrete QAT activation boundaries and change actions
substantially. Default MLX TF32 diagnostic failures are retained in probes.json;
full-float32 configuration was fixed before benchmarks and held-out evaluation.

## Measurement method and limits

The failure ledger retains 6 initial profiling-harness invocations
that could not write into a missing output directory. A regression-tested fix
created the directory before profiling, and the successful repeated profiles are
linked via `resolved_by`. Unresolved failures: 0. No export or closed-loop
runtime failure was discarded. Timing and held-out policies were not rerun to
select favorable results.

Raw per-call times live under each results root's workers/bench directory. Three
fresh process repetitions, randomized backend order, 100 warmups and 300 timed calls
per batch (1/8/64); Core ML exports support batch 1 only and are not silently looped
to mimic larger batches. Outputs are materialized to NumPy after synchronization.
Throughput equals batch/mean-call-time, not an asynchronous launch rate.
Normalization+inference is timed separately. Closed-loop simulation-step time is
reported separately from deployed inference. Teacher action discrepancy is measured
at the same states visited by the deployed policy, outside its inference timer.

Cold process timing includes imports from the early worker timer through first output;
parent launch-to-exit includes interpreter/exit overhead. Load and first-action times
are separate. Input fixture loading is included in process-to-first-action. File and
compiler caches are not flushed, so these are process-cold, not machine-cold tests.
CPU intra-op one thread; PyTorch inter-op retains its default, with no parallel
branches in these serial MLPs. ONNX sequential CPU provider uses one intra/inter-op
thread. Core ML and Metal scheduling are opaque. Background OS load and temperature
were not controlled; repeat medians/std and raw P95/P99 reveal some variability.
Model compilation/export occurs outside steady-state inference timing.

Serialized bytes include model files and required normalization metadata. Logical
weight/initializer bytes are different from total process RSS. The CSV separates
encoded_weight_bytes and known retained tensor payloads from opaque runtime residency.
Core ML weight-blob bytes and ONNX initializer bytes are measured from actual artifacts;
physical per-model residency is not exposed. Storage-only unpacking's resident weights
are counted as FP32, and integer Torch correction buffers are included. Process RSS includes
runtime libraries, allocator caches and shared pages; deltas can be noisy and should
not be interpreted as exact per-model physical memory. MLX active/peak allocations
are recorded when available. No energy mechanism was used.

Development seeds: 11,000,000–11,000,019. Final artifacts are hashed before one
held-out evaluation on 12,000,000–12,000,099. No tuning on held-out outcomes.
Only teacher/training seed 0 is used; these are deployment parity comparisons,
not training-seed generalization estimates. Repeated control groups reuse episode
seeds; total episode count is not a count of independent tasks. Task comparisons across source checkpoints
also reflect different learning recipes and budgets. Focus on a backend versus the
same checkpoint's source reference when assessing preserved task performance.

## Reproduction and artifacts

```sh
uv sync --locked --group deployment
.venv/bin/python scripts/benchmark_deployment.py --plan configs/deployment/m5.json --stage all
.venv/bin/python scripts/benchmark_deployment.py --plan configs/deployment/ort4.json --stage all
.venv/bin/python scripts/report_deployment.py
QUANTRL_DEPLOYMENT_METAL_TESTS=1 .venv/bin/pytest -q -rs
.venv/bin/ruff check .
.venv/bin/mypy
```

Prepare is forbidden once held-out manifests exist. For a complete rerun, copy plans
and choose new artifact/results directories; for resume, run stages individually
and existing worker results are reused. Export a single actor with
`python scripts/export_actor.py CHECKPOINT --backend BACKEND --output DIRECTORY`.
All deployed weights/models are under runs/deployment_m5 and runs/deployment_ort4,
intentionally gitignored. Raw measurements and reports are tracked; back up exported
model files separately. No original checkpoint was modified. No paid compute,
physical SO-101/SO-102 deployment, push to main or release publication was performed.

## Sources

- [ONNX Runtime quantization and low-bit operators](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [MLX quantized_matmul](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html)
- [MLX numerical precision](https://ml-explore.github.io/mlx/build/html/usage/precision.html)
- [MLX TF32 configuration](https://ml-explore.github.io/mlx/build/html/usage/environment_variables.html)
- [Core ML weight compression semantics](https://apple.github.io/coremltools/source/coremltools.optimize.coreml.quantization.html)
