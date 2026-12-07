# Actual low-precision robotic-policy inference on Apple M5

<!-- BOUNDED_ANALYSIS_START -->
## Bounded explanation of the deployment results

### Bounded explanation: evidence, not a new sweep

This analysis reuses the 168,300 timed calls and 6,900 held-out rollouts. No policies were trained, no task seeds were reevaluated, and no new latency benchmark was added. Only two one-second stack samples (Reach QAT4, batches 1 and 64) were collected to resolve ONNX INT4 implementation identity; warmup/target loops exist solely to obtain stacks, not new performance results. Original timings, profiles, model files, checkpoints and aggregate CSVs are preserved.

Conclusion: there is a clear storage benefit, but no dependable batch-1 latency win over optimized ONNX FP32 in these small actors. The CPU INT4 path actually converts packed values to floating-point computation; the INT8 path is genuinely integer dot-product execution but adds conversions and less-fused graph work. Small matrices and fixed runtime/preprocessing costs limit the value of faster arithmetic. The relative causal contribution of each cost was not isolated experimentally.

### Deployment stage complete — Core ML W4 Push regression

**Core ML W4 Push is not a task-preserving replacement:** success falls from 100/100 for the FP32 source to 87/100 on the same held-out seeds (−13 percentage points; 13 paired losses, zero wins). Mean final goal error rises from 0.02190 m to 0.04257 m. The serialized deployment package shrinks 6.80× to 81.90 KiB, but its 33.21 µs median call latency is essentially unchanged from its same-runtime FP32 control (33.58 µs), and slower than optimized ONNX FP32. This is new weight-only PTQ with floating-point runtime computation, not faithful QAT transfer. Reach W4 retains 100% success but has substantial action deviation; task success alone does not establish parity.

**Keep four measurements separate:** serialized package/encoded weight bytes describe files; retained tensor payload and process RSS describe different runtime-memory quantities (opaque allocator/prepacking buffers prevent an exact isolated footprint); arithmetic precision describes the executed multiply/accumulation; latency is measured at the stated synchronized host boundary. File compression does not prove proportional RAM savings or faster arithmetic. No further experiments are needed for this completed stage; see docs/DEPLOYMENT_HANDOFF.md for local integration and artifact preservation.

### Precision × storage × latency × task performance: paired ONNX controls

| Source | Execution variant | Grid/stored bits | Deployment KiB | Size reduction | B1 median µs | Success vs source |
| --- | --- | --- | --- | --- | --- | --- |
| reach_qat4 | ort_fp32 | 4/32 | 280.39 | 1.00× | 9.17 | 100% (+0 pp) |
| reach_qat4 | ort_int8 | 4/8 | 78.13 | 3.59× | 8.29 | 100% (+0 pp) |
| reach_qat4 | ort_packed4 | 4/4 | 53.49 | 5.24× | 12.42 | 100% (+0 pp) |
| push_qat4 | ort_fp32 | 4/32 | 554.57 | 1.00× | 11.54 | 61% (+0 pp) |
| push_qat4 | ort_int8 | 4/8 | 150.17 | 3.69× | 11.04 | 61% (+0 pp) |
| push_qat4 | ort_packed4 | 4/4 | 96.79 | 5.73× | 19.83 | 61% (+0 pp) |


### Experimentally demonstrated explanations

1. **Extra graph dispatch and reduced fusion:** the saved optimized QAT4 FP32 graph uses FusedGemm for each linear (with bias/activation fusion), while INT8 retains casts, explicit MatMulInteger, scale multiplication, bias addition and ReLU/tanh. The node counts below are measured execution-graph facts, not estimates of the fraction of warm latency spent dispatching. The FP32 QAT baseline already performs Div/Round/Clip/Mul, so this is not an unfair comparison against an unquantized policy.
2. **Actual INT4 unpack/dequantization:** matching source and local stack samples identify FP32 compute (details below). INT4 compression removes bytes, not floating-point multiply work; unpacking, scale/offset application and weaker fusion remain.
3. **Fixed host/runtime cost is visible:** normalization+inference medians add roughly several microseconds to the ONNX call boundary. MLX host-to-host calls are hundreds of microseconds even for small actors, and change little as batch rises from 1 to 64; this supports a substantial fixed-cost component. The saved experiment did not separately time GPU kernel execution, transfer, graph construction and synchronization, so none is assigned an exact percentage.
4. **No stable small INT8 win across groups:** primary Reach/Push QAT4 medians are 8.209/10.875 µs FP32 versus 8.791/11.5205 µs INT8; supplemental controls reverse the ordering (9.167/11.542 versus 8.292/11.042 µs). This variability prevents a dependable batch-1 speedup claim. The exact cause of round-to-round shifts (OS scheduling, clocks, temperature, process/cache state) was not instrumented.
5. **FP16 file types are not proof of FP16 arithmetic:** saved ORT CPU profiles show FLOAT FusedGemm input/output types and conversion Casts for FP16 exports. Their numerical approximation costs can remain even when the runtime promotes the multiply.

### Kernel dispatch evidence (one instrumented first call)

| Source | Graph | CPU kernel nodes | Saved optimized operator inventory |
| --- | --- | --- | --- |
| reach_qat4 | ort_fp32 | 15 | Div×3, Round×3, Clip×3, Mul×3, FusedGemm×3 |
| reach_qat4 | ort_int8 | 27 | Div×3, Round×3, Clip×3, Cast×6, MatMulInteger×3, Mul×3, Add×3, Relu×2, Tanh×1 |
| reach_qat4 | ort_packed4 | 18 | Div×3, Round×3, Clip×3, Mul×3, MatMulNBits×3, Relu×2, Tanh×1 |
| push_qat4 | ort_fp32 | 20 | Div×4, Round×4, Clip×4, Mul×4, FusedGemm×4 |
| push_qat4 | ort_int8 | 36 | Div×4, Round×4, Clip×4, Cast×8, MatMulInteger×4, Mul×4, Add×4, Relu×3, Tanh×1 |
| push_qat4 | ort_packed4 | 24 | Div×4, Round×4, Clip×4, Mul×4, MatMulNBits×4, Relu×3, Tanh×1 |


### How to interpret the profiles

The original ORT profiles record one instrumented first call per session. Their coarse microsecond durations include first-call and profiler effects; summing them or dividing them by the independent steady-state medians would give a misleading cost breakdown. The two stack samples are also statistical snapshots, not a timing decomposition. Graph counts, provider, operand types and kernel identity are strong evidence; a precise attribution such as “dequantization caused X% of the slowdown” is not supported.

### Verified ONNX packed INT4 route on this M5

The installed wheel is ONNX Runtime 1.32.0, build commit fab30a4; source files are pinned to the matching v1.32.0 tag and hashed in analysis/source/manifest.json. The exported nodes set bits=4, block_size=32 and accuracy_level=0, with FP32 activations. GetComputeType<float> selects SQNBIT_CompFp32 unless accuracy_level=4 requests the available INT8 path.

**Batch 1, directly sampled:** the installed library executes sqnbitgemm_neon::SQ4BitGemmM1Kernel_CompFp32. Its matching implementation masks/shifts packed nibbles, converts them into float vectors, subtracts the zero point, multiplies by FP32 scales and accumulates with vfmaq_f32. Dequantization is interleaved in the GEMV loop; this is not a persistent full FP32 weight copy and is not native INT4 integer multiply/accumulate.

**Batch 64, directly sampled:** SQ4BitGemm_CompFp32 calls SQ4BitBlkDequantBForSgemm_CompFp32 and FP32 SGEMM assembly. The source dequantizes N=32-column tiles into a reusable float scratch buffer before SGEMM. This occurs during execution, rather than simply unpacking all weights once at session load. Batch 8 follows the matching multirow source branch; it was not separately stack-sampled.

Prepacking at initialization is a separate layout transformation; it does not eliminate execution-time conversion in the sampled CompFp32 route. The scratch for K=256, N-tile=32 is 32 KiB (ceil(K/32)×32×32×4), reused across tiles; it is not an entire resident FP32 model. Do not extrapolate this conclusion to a different accuracy level, runtime build, CPU, CUDA kernel or Neural Engine. The explicit MatMulInteger export is a different, genuine INT8/INT32 route.

### Plausible mechanisms that were not proven by these measurements

**Cache and bandwidth:** repeated warm actors have only about 275 KiB (Reach) or 547 KiB (Push) of FP32 weight+bias payload. Cache residency is plausible, reducing the value of fewer DRAM bytes, but no cache-hit or memory-controller counters were collected. We cannot identify either DRAM bandwidth or cache bandwidth as the measured bottleneck. Dividing model bytes by wall time would not measure hardware bandwidth.

**Small matrix efficiency:** Reach uses 13→256→256→4 and Push 28→256→256→256→4: only 69,888 or 139,264 MACs per action. Batch 1 is matrix-vector-like; the tiny input widths and four-output head can underutilize SIMD tiling and amortize packing poorly. Those dimensions are measured, but their isolated latency effect was not benchmarked.

**Packing metadata/padding:** original first-layer K=13/28 becomes stored K=32 for ORT packed blocks or K=64 for MLX. Existing per-output scales are repeated over groups; MLX also stores affine offsets. This demonstrably reduces the package compression below the ideal 8× for FP32→W4. Whether padding itself is a dominant execution cost was not measured; ORT still receives the original K. MLX uses zero-padded activations to match its stored group width.

**Host and Python overhead:** the API includes finite-input checks, framework dispatch, NumPy conversion, and Metal synchronization. Their existence and included boundaries are certain; the claim that any one component alone dominates would need additional isolated experiments. No such sweep was undertaken.

### Actual storage reductions for every supported export format

| Variant | Stored bits | Actual package KiB range | Reduction vs own FP32 | Arithmetic / unpacking |
| --- | --- | --- | --- | --- |
| torch_fp32 | 32 | 280.70–555.13 | 1.00–1.00× | FP32 |
| torchscript_fp32 | 32 | 283.22–559.10 | 0.99–1.00× | FP32, compiled graph |
| torch_fp16 | 16 | 143.23–281.64 | 1.96–1.97× | FP16 operands; internal accumulation opaque |
| torch_int8 | 8 | 78.89–151.22 | 3.56–3.67× | INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8 |
| packed4_load_fp32 | 4 | 44.64–83.08 | 6.29–6.68× | Unpack once to FP32; FP32 matmul |
| ort_fp32 | 32 | 279.76–554.57 | 1.00–1.00× | FP32 FusedGemm |
| ort_fp16 | 16 | 142.41–281.19 | 1.96–1.97× | FP16 file / mixed graph; measured FP32 FusedGemm |
| ort_int8 | 8 | 78.13–150.17 | 3.59–3.69× | INT8 dot / INT32; FP32 elementwise |
| ort_packed4 | 4 | 53.49–96.79 | 5.24–5.73× | W4 unpack/dequantize during execution; FP32 multiply/accumulate |
| mlx_fp32 | 32 | 280.72–555.13 | 1.00–1.00× | FP32, TF32 disabled |
| mlx_fp16 | 16 | 143.25–281.66 | 1.96–1.97× | FP16 operands; internal accumulation opaque |
| mlx_packed4 | 4 | 59.93–103.73 | 4.69–5.35× | Packed W4 / FP32 input; Metal kernel, ISA not verified |
| coreml_fp32 | 32 | 282.46–560.25 | 1.00–1.00× | FP32 graph; Core ML CPU |
| coreml_fp16 | 16 | 145.33–288.05 | 1.92–1.96× | FP16 graph; internal promotions opaque |
| coreml_w4 | 4 | 44.31–81.90 | 6.38–6.80× | New W4 weight-only PTQ; floating-point Core ML computation |


### Storage accounting and precision qualifications

Every package number includes the actual required model/weight files, normalization manifest and deployment descriptor; unused profiling models are excluded. Ratios use the same runtime, source checkpoint and timing group FP32 export, not the oversized training checkpoint. Ranges span the applicable source cases, whose architectures differ; the full table/CSV provides every exact byte count.

Encoded initializer/weight payload bytes and retained tensor payload estimates remain separate in precision_comparison.csv. Core ML and ORT internal allocator/prepacking residency is opaque. Storage-only packed4_load_fp32 expands its weights back to FP32; it therefore has compressed files without low-bit resident matrices or arithmetic. INT8 containers occupy 8 bits even for 4/5-bit trained grids. Core ML W4 is a separately labeled new weight-only PTQ recipe, not faithful QAT transfer; FP16 variants are approximations. Five-bit nibble packing was correctly refused. Savings in a sub-MiB model do not establish meaningful 16-GiB system-memory savings, and total process RSS includes much larger libraries.

### Existing larger-batch trade-offs (no new measurements)

| Source | Variant | B1 / B8 / B64 median call µs | B1 / B8 / B64 thousand actions/s | B64 throughput gain vs B1 |
| --- | --- | --- | --- | --- |
| reach_qat4 | ort_fp32 | 9.17 / 15.79 / 41.67 | 107.1 / 490.6 / 1523.2 | 14.2× |
| reach_qat4 | ort_int8 | 8.29 / 12.38 / 47.81 | 114.2 / 632.6 / 1316.6 | 11.5× |
| reach_qat4 | ort_packed4 | 12.42 / 24.29 / 105.21 | 78.9 / 321.5 / 606.1 | 7.7× |
| reach_qat4 | mlx_fp32 | 216.90 / 227.90 / 233.88 | 4.6 / 35.0 / 272.4 | 59.1× |
| reach_qat4 | mlx_packed4 | 224.00 / 226.25 / 238.92 | 4.5 / 35.2 / 267.0 | 59.9× |
| reach_qat4 | torch_fp32 | 21.25 / 31.04 / 57.75 | 46.6 / 250.6 / 1102.1 | 23.7× |
| reach_qat4 | torch_int8 | 49.96 / 220.23 / 1559.48 | 19.6 / 36.1 / 40.7 | 2.1× |
| push_qat4 | ort_fp32 | 11.54 / 21.58 / 62.38 | 84.0 / 356.5 / 1015.5 | 12.1× |
| push_qat4 | ort_int8 | 11.04 / 16.83 / 80.44 | 86.0 / 449.1 / 792.4 | 9.2× |
| push_qat4 | ort_packed4 | 19.83 / 42.21 / 190.48 | 48.0 / 184.1 / 334.2 | 7.0× |
| push_qat4 | mlx_fp32 | 324.94 / 253.42 / 261.50 | 3.0 / 31.3 / 243.1 | 82.2× |
| push_qat4 | mlx_packed4 | 248.79 / 255.08 / 276.00 | 4.0 / 31.2 / 232.1 | 57.9× |
| push_qat4 | torch_fp32 | 28.79 / 43.46 / 83.52 | 34.3 / 181.9 / 768.1 | 22.4× |
| push_qat4 | torch_int8 | 86.35 / 418.56 / 3173.85 | 11.6 / 19.0 / 20.2 | 1.7× |


### What changes with batching

ONNX INT8 improves QAT4 batch-8 median latency over its own FP32 controls in both timing groups (about 1.13–1.28×), while at batch 64 it loses that advantage. In the supplemental group, Reach INT8 B64 is 47.81 versus 41.67 µs FP32; Push is 80.44 versus 62.38 µs. Packed ONNX INT4 remains slower at B8 and B64: 105.21 versus 41.67 µs (Reach B64), and 190.48 versus 62.38 µs (Push B64).

MLX latency is nearly flat across these batches and throughput rises strongly, consistent with amortizing fixed cost, but its B64 throughput still trails the measured optimized CPU FP32 path. An independent single robot cannot use a 64-action batch to reduce its next-action delay. Batch throughput can matter for many independent robots/environments; temporal batching adds waiting or changes control semantics.

Throughput is batch/mean measured call time; it is not the reciprocal of median latency. The table reports both without conflating them. Larger-batch task success was not evaluated: all closed-loop performance comparisons use B1. These data do not test fully GPU-resident inputs or asynchronous pipelines.

### Closed-loop success relative to each source checkpoint

| Source checkpoint | Reference | Export | Success | Change | Paired wins | Paired losses |
| --- | --- | --- | --- | --- | --- | --- |
| reach_fp32 | 100% | torch_reference | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | torch_fp32 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | torch_fp16 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | torchscript_fp32 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | ort_fp32 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | ort_fp16 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | mlx_fp32 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | mlx_fp16 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | coreml_fp32 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | coreml_fp16 | 100% | 0 pp | 0 | 0 |
| reach_fp32 | 100% | coreml_w4 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | torch_reference | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | torch_fp32 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | torch_fp16 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | torchscript_fp32 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | torch_int8 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | packed4_load_fp32 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | ort_fp32 | 100% | 0 pp | 0/0 | 0/0 |
| reach_qat4 | 100% | ort_fp16 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | ort_int8 | 100% | 0 pp | 0/0 | 0/0 |
| reach_qat4 | 100% | mlx_fp32 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | mlx_fp16 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | mlx_packed4 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | coreml_fp32 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | coreml_fp16 | 100% | 0 pp | 0 | 0 |
| reach_qat4 | 100% | ort_packed4 | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | torch_reference | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | torch_fp32 | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | torch_fp16 | 99% | -1 pp | 0 | 1 |
| push_fp32 | 100% | torchscript_fp32 | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | ort_fp32 | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | ort_fp16 | 99% | -1 pp | 0 | 1 |
| push_fp32 | 100% | mlx_fp32 | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | mlx_fp16 | 99% | -1 pp | 0 | 1 |
| push_fp32 | 100% | coreml_fp32 | 99% | -1 pp | 0 | 1 |
| push_fp32 | 100% | coreml_fp16 | 100% | 0 pp | 0 | 0 |
| push_fp32 | 100% | coreml_w4 | 87% | -13 pp | 0 | 13 |
| push_qat4 | 61% | torch_reference | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | torch_fp32 | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | torch_fp16 | 72% | 11 pp | 23 | 12 |
| push_qat4 | 61% | torchscript_fp32 | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | torch_int8 | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | packed4_load_fp32 | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | ort_fp32 | 61% | 0 pp | 0/0 | 0/0 |
| push_qat4 | 61% | ort_fp16 | 68% | 7 pp | 22 | 15 |
| push_qat4 | 61% | ort_int8 | 61% | 0 pp | 0/0 | 0/0 |
| push_qat4 | 61% | mlx_fp32 | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | mlx_fp16 | 69% | 8 pp | 20 | 12 |
| push_qat4 | 61% | mlx_packed4 | 62% | 1 pp | 1 | 0 |
| push_qat4 | 61% | coreml_fp32 | 61% | 0 pp | 0 | 0 |
| push_qat4 | 61% | coreml_fp16 | 63% | 2 pp | 19 | 17 |
| push_qat4 | 61% | ort_packed4 | 61% | 0 pp | 0 | 0 |
| push_qat5 | 97% | torch_reference | 97% | 0 pp | 0 | 0 |
| push_qat5 | 97% | torch_fp32 | 97% | 0 pp | 0 | 0 |
| push_qat5 | 97% | torch_int8 | 97% | 0 pp | 0 | 0 |
| push_qat5 | 97% | ort_fp32 | 98% | 1 pp | 1 | 0 |
| push_qat5 | 97% | ort_int8 | 97% | 0 pp | 0 | 0 |
| reach_qat8 | 100% | torch_reference | 100% | 0 pp | 0 | 0 |
| reach_qat8 | 100% | torch_fp32 | 100% | 0 pp | 0 | 0 |
| reach_qat8 | 100% | torch_int8 | 100% | 0 pp | 0 | 0 |
| reach_qat8 | 100% | ort_int8 | 100% | 0 pp | 0 | 0 |
| push_qat8 | 100% | torch_reference | 100% | 0 pp | 0 | 0 |
| push_qat8 | 100% | torch_fp32 | 100% | 0 pp | 0 | 0 |
| push_qat8 | 100% | torch_int8 | 100% | 0 pp | 0 | 0 |
| push_qat8 | 100% | ort_int8 | 100% | 0 pp | 0 | 0 |


### Task-performance interpretation

Each row uses the same 100 held-out seeds per source (12,000,000–12,000,099), teacher/training seed 0. Changes are absolute percentage points; paired wins/losses compare the exact same episode seed list, not independent estimates. Repeated control groups are shown as ranges/slash-separated counts and are not additional independent tasks. Per-episode records, final distance and action discrepancy are retained in the full CSV.

The faithful INT8 and packed paths generally track their source's success; Reach QAT4 stays at 100%. Push QAT4 reference/CPU INT4 are 61%, MLX packed is 62%; the single paired gain does not establish improved policy quality. Tiny accumulation differences can change a nonlinear closed-loop trajectory, so “faithful grid” is not a promise of bitwise-identical trajectories. FP16 and new Core ML PTQ may have large action errors without always lowering success; success alone is not numerical parity. Comparing Push QAT4's task score with the FP32 teacher also changes the learned source policy, not merely the backend.

### Review of all 18 skipped tests

**2 intentional FP32→INT8 combinations:** torch_int8 and ort_int8 do not silently calibrate/requantize an FP32 source. These cases were outside the supported source/backend contract; explicit rejection tests pass. Genuine QAT INT8 parity executes at 4 and 8 bits in pytest, and existing 5-bit deployment artifacts have real parity and closed-loop results.

**4 intentional non-W4→packed4 combinations:** packed4_load_fp32 and ort_packed4 with source widths 32 or 8 would require changing the trained quantization. The cases were skipped deliberately; rejection checks and positive W4 packing/parity tests ran. These do not conceal an unsupported W4 kernel.

**10 unavailable CUDA cases:** device resolution (1), SAC update at four bit widths (4), quantized gradients (1), FP32 PTQ equality (1), checkpoint-to-CPU loading (1), seeded repeatability (1), and exact resume (1). CUDA is absent on Apple M5. CPU/MPS versions ran; no CUDA portability, speed or reproducibility is established. These skips do not affect the CPU/Metal/Core ML/ONNX M5 measurements.

**2 Linux-only EGL/OSMesa render cases:** graphics backends are unavailable on macOS. Headless policy inference does not render, and the automatic macOS rendering test passed. Linux rendering portability remains unverified by this Mac run.

The recorded suite is 366 passed, 18 skipped, zero failures, with QUANTRL_DEPLOYMENT_METAL_TESTS=1; no Metal parity case was skipped. Separate coverage limits still matter: Core ML correctness is supported by actual export/parity/closed-loop artifacts rather than a dedicated pytest backend matrix; the converter warns that this torch version exceeds its tested range. The tests do not certify all library/OS versions, batched closed-loop behavior, energy, or other hardware. Twelve warnings are TorchScript deprecations, not skipped cases or permission failures.

### What reasonably generalizes—and what does not

General principles: storage precision does not determine arithmetic precision; dequantization/conversion/fixed-dispatch costs can erase arithmetic gains; fusion and batching affect the break-even point; a like-for-like runtime baseline is essential; a model's task score is not proof of numerical parity.

Specific findings: the actual timings and group-order reversals, 13/28-input and four-output shapes, sub-MiB working sets, the sampled ORT 1.32.0 ARM CompFp32 paths, Core ML CPU_ONLY, and this host-synchronous MLX implementation on M5. We cannot transfer the latency conclusion to large networks, recurrent/attention policies, different CPU kernels/accuracy levels, Neural Engine, integer-only hardware, or GPU-resident multi-robot workloads. The precise causal shares of cache behavior, unpacking, operator dispatch and thermal/OS noise remain unmeasured.

For these saved actors and the tested synchronous B1 boundary, optimized ONNX FP32 remains the simplest low-latency default. Choose low-bit exports when deployment/transfer storage matters, while retaining the measured precision and task-performance qualifications. No universal “quantization never helps” conclusion is warranted.

### All 69 exact precision/storage/latency/performance comparisons

| Group/source | Variant | Grid/stored bits | KiB | Size ratio | B1 median/P95/P99 µs | Success Δ pp | Goal error m | Arithmetic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deployment/reach_fp32 | torch_reference | 32/32 | 3075.86 | - | 16.50/19.21/20.67 | 100% (+0) | 0.03437 | FP32 / fake quantization (research reference) |
| deployment/reach_fp32 | torch_fp32 | 32/32 | 280.70 | 1.00× | 11.21/12.29/15.38 | 100% (+0) | 0.03437 | FP32 |
| deployment/reach_fp32 | torch_fp16 | 32/16 | 143.23 | 1.96× | 12.46/16.46/18.08 | 100% (+0) | 0.03437 | FP16 operands; internal accumulation opaque |
| deployment/reach_fp32 | torchscript_fp32 | 32/32 | 283.22 | 0.99× | 9.46/10.29/12.54 | 100% (+0) | 0.03437 | FP32, compiled graph |
| deployment/reach_fp32 | ort_fp32 | 32/32 | 279.76 | 1.00× | 7.17/8.33/10.83 | 100% (+0) | 0.03437 | FP32 FusedGemm |
| deployment/reach_fp32 | ort_fp16 | 32/16 | 142.41 | 1.96× | 6.67/8.42/10.58 | 100% (+0) | 0.03437 | FP16 file / mixed graph; measured FP32 FusedGemm |
| deployment/reach_fp32 | mlx_fp32 | 32/32 | 280.72 | 1.00× | 200.96/228.30/244.18 | 100% (+0) | 0.03437 | FP32, TF32 disabled |
| deployment/reach_fp32 | mlx_fp16 | 32/16 | 143.25 | 1.96× | 197.83/219.75/229.08 | 100% (+0) | 0.03437 | FP16 operands; internal accumulation opaque |
| deployment/reach_fp32 | coreml_fp32 | 32/32 | 282.46 | 1.00× | 32.15/37.50/47.51 | 100% (+0) | 0.03437 | FP32 graph; Core ML CPU |
| deployment/reach_fp32 | coreml_fp16 | 32/16 | 145.33 | 1.94× | 33.17/37.38/42.42 | 100% (+0) | 0.03437 | FP16 graph; internal promotions opaque |
| deployment/reach_fp32 | coreml_w4 | 32/4 | 44.31 | 6.38× | 34.00/38.42/42.05 | 100% (+0) | 0.03674 | New W4 weight-only PTQ; floating-point Core ML computation |
| deployment/reach_qat4 | torch_reference | 4/32 | 3079.32 | - | 197.15/215.00/233.84 | 100% (+0) | 0.02105 | FP32 / fake quantization (research reference) |
| deployment/reach_qat4 | torch_fp32 | 4/32 | 280.78 | 1.00× | 21.25/24.84/28.79 | 100% (+0) | 0.02105 | FP32 |
| deployment/reach_qat4 | torch_fp16 | 4/16 | 143.31 | 1.96× | 21.21/26.67/30.63 | 100% (+0) | 0.02055 | FP16 operands; internal accumulation opaque |
| deployment/reach_qat4 | torchscript_fp32 | 4/32 | 284.36 | 0.99× | 16.83/20.55/23.92 | 100% (+0) | 0.02105 | FP32, compiled graph |
| deployment/reach_qat4 | torch_int8 | 4/8 | 78.89 | 3.56× | 49.96/57.38/63.00 | 100% (+0) | 0.02105 | INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8 |
| deployment/reach_qat4 | packed4_load_fp32 | 4/4 | 44.64 | 6.29× | 20.50/23.50/26.21 | 100% (+0) | 0.02105 | Unpack once to FP32; FP32 matmul |
| deployment/reach_qat4 | ort_fp32 | 4/32 | 280.39 | 1.00× | 8.21/9.46/11.55 | 100% (+0) | 0.02105 | FP32 FusedGemm |
| deployment/reach_qat4 | ort_fp16 | 4/16 | 143.02 | 1.96× | 11.00/13.59/15.43 | 100% (+0) | 0.02054 | FP16 file / mixed graph; measured FP32 FusedGemm |
| deployment/reach_qat4 | ort_int8 | 4/8 | 78.13 | 3.59× | 8.79/11.96/16.00 | 100% (+0) | 0.02105 | INT8 dot / INT32; FP32 elementwise |
| deployment/reach_qat4 | mlx_fp32 | 4/32 | 280.80 | 1.00× | 216.90/233.34/242.47 | 100% (+0) | 0.02105 | FP32, TF32 disabled |
| deployment/reach_qat4 | mlx_fp16 | 4/16 | 143.33 | 1.96× | 218.92/243.42/347.10 | 100% (+0) | 0.02045 | FP16 operands; internal accumulation opaque |
| deployment/reach_qat4 | mlx_packed4 | 4/4 | 59.93 | 4.69× | 224.00/244.68/263.72 | 100% (+0) | 0.02105 | Packed W4 / FP32 input; Metal kernel, ISA not verified |
| deployment/reach_qat4 | coreml_fp32 | 4/32 | 284.99 | 1.00× | 33.29/37.92/50.09 | 100% (+0) | 0.02105 | FP32 graph; Core ML CPU |
| deployment/reach_qat4 | coreml_fp16 | 4/16 | 148.47 | 1.92× | 33.42/39.00/58.48 | 100% (+0) | 0.02076 | FP16 graph; internal promotions opaque |
| deployment/push_fp32 | torch_reference | 32/32 | 6076.44 | - | 20.96/24.13/27.54 | 100% (+0) | 0.02190 | FP32 / fake quantization (research reference) |
| deployment/push_fp32 | torch_fp32 | 32/32 | 555.01 | 1.00× | 15.04/18.34/21.58 | 100% (+0) | 0.02190 | FP32 |
| deployment/push_fp32 | torch_fp16 | 32/16 | 281.54 | 1.97× | 15.75/22.00/25.08 | 99% (-1) | 0.02732 | FP16 operands; internal accumulation opaque |
| deployment/push_fp32 | torchscript_fp32 | 32/32 | 557.56 | 1.00× | 12.33/15.00/16.46 | 100% (+0) | 0.02190 | FP32, compiled graph |
| deployment/push_fp32 | ort_fp32 | 32/32 | 553.73 | 1.00× | 8.62/10.17/14.75 | 100% (+0) | 0.02171 | FP32 FusedGemm |
| deployment/push_fp32 | ort_fp16 | 32/16 | 280.37 | 1.97× | 8.25/10.29/12.67 | 99% (-1) | 0.02538 | FP16 file / mixed graph; measured FP32 FusedGemm |
| deployment/push_fp32 | mlx_fp32 | 32/32 | 555.03 | 1.00× | 206.38/395.47/522.88 | 100% (+0) | 0.02194 | FP32, TF32 disabled |
| deployment/push_fp32 | mlx_fp16 | 32/16 | 281.56 | 1.97× | 300.04/363.79/373.75 | 99% (-1) | 0.02271 | FP16 operands; internal accumulation opaque |
| deployment/push_fp32 | coreml_fp32 | 32/32 | 556.87 | 1.00× | 33.58/38.12/44.72 | 99% (-1) | 0.02218 | FP32 graph; Core ML CPU |
| deployment/push_fp32 | coreml_fp16 | 32/16 | 283.86 | 1.96× | 33.40/37.38/40.51 | 100% (+0) | 0.02298 | FP16 graph; internal promotions opaque |
| deployment/push_fp32 | coreml_w4 | 32/4 | 81.90 | 6.80× | 33.21/50.39/70.04 | 87% (-13) | 0.04257 | New W4 weight-only PTQ; floating-point Core ML computation |
| deployment/push_qat4 | torch_reference | 4/32 | 6080.78 | - | 347.69/377.68/404.68 | 61% (+0) | 0.06796 | FP32 / fake quantization (research reference) |
| deployment/push_qat4 | torch_fp32 | 4/32 | 555.11 | 1.00× | 28.79/32.58/36.75 | 61% (+0) | 0.06796 | FP32 |
| deployment/push_qat4 | torch_fp16 | 4/16 | 281.64 | 1.97× | 28.71/35.71/45.60 | 72% (+11) | 0.04912 | FP16 operands; internal accumulation opaque |
| deployment/push_qat4 | torchscript_fp32 | 4/32 | 559.10 | 0.99× | 21.46/24.84/28.38 | 61% (+0) | 0.06796 | FP32, compiled graph |
| deployment/push_qat4 | torch_int8 | 4/8 | 151.20 | 3.67× | 86.35/95.96/106.34 | 61% (+0) | 0.06743 | INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8 |
| deployment/push_qat4 | packed4_load_fp32 | 4/4 | 83.08 | 6.68× | 28.19/32.75/36.38 | 61% (+0) | 0.06796 | Unpack once to FP32; FP32 matmul |
| deployment/push_qat4 | ort_fp32 | 4/32 | 554.57 | 1.00× | 10.88/13.00/14.96 | 61% (+0) | 0.06763 | FP32 FusedGemm |
| deployment/push_qat4 | ort_fp16 | 4/16 | 281.19 | 1.97× | 12.88/15.38/16.96 | 68% (+7) | 0.04584 | FP16 file / mixed graph; measured FP32 FusedGemm |
| deployment/push_qat4 | ort_int8 | 4/8 | 150.17 | 3.69× | 11.52/14.92/17.00 | 61% (+0) | 0.06865 | INT8 dot / INT32; FP32 elementwise |
| deployment/push_qat4 | mlx_fp32 | 4/32 | 555.13 | 1.00× | 324.94/483.37/517.39 | 61% (+0) | 0.06731 | FP32, TF32 disabled |
| deployment/push_qat4 | mlx_fp16 | 4/16 | 281.66 | 1.97× | 236.75/262.01/270.17 | 69% (+8) | 0.05620 | FP16 operands; internal accumulation opaque |
| deployment/push_qat4 | mlx_packed4 | 4/4 | 103.73 | 5.35× | 248.79/272.97/284.68 | 62% (+1) | 0.06809 | Packed W4 / FP32 input; Metal kernel, ISA not verified |
| deployment/push_qat4 | coreml_fp32 | 4/32 | 560.25 | 1.00× | 34.23/39.42/50.32 | 61% (+0) | 0.06798 | FP32 graph; Core ML CPU |
| deployment/push_qat4 | coreml_fp16 | 4/16 | 288.05 | 1.94× | 33.25/41.26/60.94 | 63% (+2) | 0.06200 | FP16 graph; internal promotions opaque |
| deployment/push_qat5 | torch_reference | 5/32 | 6080.78 | - | 342.92/365.85/387.78 | 97% (+0) | 0.03527 | FP32 / fake quantization (research reference) |
| deployment/push_qat5 | torch_fp32 | 5/32 | 555.11 | 1.00× | 29.29/35.71/37.46 | 97% (+0) | 0.03527 | FP32 |
| deployment/push_qat5 | torch_int8 | 5/8 | 151.21 | 3.67× | 83.83/95.54/108.14 | 97% (+0) | 0.03531 | INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8 |
| deployment/push_qat5 | ort_fp32 | 5/32 | 554.57 | 1.00× | 10.21/11.58/12.13 | 98% (+1) | 0.03493 | FP32 FusedGemm |
| deployment/push_qat5 | ort_int8 | 5/8 | 150.17 | 3.69× | 12.44/15.59/19.33 | 97% (+0) | 0.03526 | INT8 dot / INT32; FP32 elementwise |
| deployment/reach_qat8 | torch_reference | 8/32 | 3079.32 | - | 200.71/222.25/234.89 | 100% (+0) | 0.01327 | FP32 / fake quantization (research reference) |
| deployment/reach_qat8 | torch_fp32 | 8/32 | 280.79 | 1.00× | 21.92/25.09/27.71 | 100% (+0) | 0.01327 | FP32 |
| deployment/reach_qat8 | torch_int8 | 8/8 | 78.90 | 3.56× | 56.54/64.62/67.62 | 100% (+0) | 0.01328 | INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8 |
| deployment/reach_qat8 | ort_int8 | 8/8 | 79.43 | - | 9.54/13.04/14.54 | 100% (+0) | 0.01328 | INT8 dot / INT32; FP32 elementwise |
| deployment/push_qat8 | torch_reference | 8/32 | 6080.78 | - | 342.04/364.17/389.88 | 100% (+0) | 0.02015 | FP32 / fake quantization (research reference) |
| deployment/push_qat8 | torch_fp32 | 8/32 | 555.13 | 1.00× | 28.46/32.25/36.17 | 100% (+0) | 0.02015 | FP32 |
| deployment/push_qat8 | torch_int8 | 8/8 | 151.22 | 3.67× | 91.25/99.33/106.26 | 100% (+0) | 0.02018 | INT8 dot / INT32; FP32 elementwise; INT64 offset correction for unsigned A8 |
| deployment/push_qat8 | ort_int8 | 8/8 | 152.62 | - | 13.08/16.63/19.54 | 100% (+0) | 0.02014 | INT8 dot / INT32; FP32 elementwise |
| deployment_ort4/reach_qat4 | ort_fp32 | 4/32 | 280.39 | 1.00× | 9.17/12.42/14.92 | 100% (+0) | 0.02105 | FP32 FusedGemm |
| deployment_ort4/reach_qat4 | ort_int8 | 4/8 | 78.13 | 3.59× | 8.29/12.67/13.88 | 100% (+0) | 0.02105 | INT8 dot / INT32; FP32 elementwise |
| deployment_ort4/reach_qat4 | ort_packed4 | 4/4 | 53.49 | 5.24× | 12.42/15.71/17.54 | 100% (+0) | 0.02105 | W4 unpack/dequantize during execution; FP32 multiply/accumulate |
| deployment_ort4/push_qat4 | ort_fp32 | 4/32 | 554.57 | 1.00× | 11.54/15.79/17.29 | 61% (+0) | 0.06763 | FP32 FusedGemm |
| deployment_ort4/push_qat4 | ort_int8 | 4/8 | 150.17 | 3.69× | 11.04/15.58/17.63 | 61% (+0) | 0.06865 | INT8 dot / INT32; FP32 elementwise |
| deployment_ort4/push_qat4 | ort_packed4 | 4/4 | 96.79 | 5.73× | 19.83/24.88/27.50 | 61% (+0) | 0.06731 | W4 unpack/dequantize during execution; FP32 multiply/accumulate |


### Evidence and reproducibility of this bounded analysis

Generated by scripts/analyze_deployment.py from unchanged benchmark_summary.json, original worker profiles/held-out outcomes, and export manifests. precision_comparison.csv, batch_comparison.csv and findings.json contain the derived numbers. The old profiles are not treated as steady-state cost decomposition. New stack samples and version-matched source are under analysis/.

Matching implementation: https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc (GetComputeType); https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/mlas/lib/qnbitgemm.cpp (SQ4BitGemm_CompFp32); https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/mlas/lib/sqnbitgemm_kernel_neon_fp32.cpp (nibble reconstruction, scale and vfmaq_f32). Microsoft source is MIT licensed; pinned copies, hashes and license are retained. Local samples identify these symbols in the installed library. Sample counts are not asserted as precise latency percentages.

Regenerate findings with `.venv/bin/python scripts/analyze_deployment.py`, then update only report text/HTML with `.venv/bin/python scripts/report_deployment.py --analysis-only`. This mode preserves original plots and all benchmark summaries. Re-running stack sampling is unnecessary to regenerate the explanation.

<!-- BOUNDED_ANALYSIS_END -->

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
  accuracy_level=0 uses FP32 activations. Matching ORT 1.32.0 source and local stack
  samples verify execution-time dequantization with FP32 FMA at B1 and tiled FP32
  SGEMM at B64, not native INT4 integer arithmetic. Isolated allocator/prepacking
  memory is unmeasured; see the bounded analysis for kernel evidence.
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
