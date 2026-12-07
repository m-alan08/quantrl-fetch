# Low-precision robotic control: V1 research report

V1 release: https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0.

## Abstract

This empirical study asks how numerical precision, training method and deployment execution affect SAC/HER robotic policies in FetchReach and FetchPush. Corrected-grid QAT can recover performance lost under PTQ, with task-dependent limits: Reach W4A4 fine-tuning reaches 100.0% versus PTQ 88.0%; Push W5A5 scratch reaches 98.7% versus PTQ 86.7% under different training budgets. Teacher-initialized distillation and bounded SAC/HER continuation yield mixed results and do not consistently outperform QAT. Actual low-bit exports reduce serialized storage but provide no dependable batch-1 acceleration over optimized ONNX FP32 on Apple M5. ONNX packed W4 dequantizes for FP32 computation. Core ML W4 Push falls from 100% to 87% success. These are engineering and empirical findings, not a new state-of-the-art algorithm or physical deployment.

## Motivation and research questions

Efficient single-robot control needs predictable next-action delay and preserved closed-loop behavior, not only smaller weight files. This project tests ten questions: the precision threshold of learned policies; QAT recovery over PTQ; fine-tune versus scratch; KD versus QAT; RL recovery after KD; Reach versus Push sensitivity; serialized storage reduction; actual acceleration; exported-policy task preservation; and limits of small MLP quantization on consumer hardware. Disturbance and detector studies remain available as supporting historical work; they are not evidence for low-bit acceleration.

## SAC, HER and actor semantics

SAC trains a stochastic squashed-Gaussian actor with twin critics and an entropy objective. HER relabels replay goals using future achieved goals for sparse-reward learning. Evaluation uses deterministic tanh(mean), not stochastic samples. Reach exports have 13→256→256→4 dimensions; Push 28→256→256→256→4. Unused log-standard-deviation head rows are removed in deployment. Original NumPy float64 observation/goal normalization, raw and normalized clipping, followed by float32 actor input are retained. Actions remain in [-1,1]^4; the Fetch environments ignore the gripper component. Critics remain FP32 in the studied actor quantization. Source: src/quantrl/{algos,envs,checkpoint.py,training.py}.

## Quantization and training methods

PTQ freezes an existing actor and calibrates quantizer ranges on separate teacher data. QAT fine-tuning continues a pretrained actor with quantization in the forward pass; scratch trains with quantization from initialization. Symmetric per-output-channel weight grids and unsigned post-ReLU activation grids characterize corrected runs/v2; older signed-grid checkpoints remain labeled historical. Biases and floating-point reference computation stay FP32. Fake quantization uses floating-point round/clip/scale operations with surrogate gradients and demonstrates numerical robustness, not integer hardware speed.

KD uses the same architecture, initialized from the teacher, with deterministic action MSE on teacher trajectories (not a smaller student architecture). Train and validation each contain 20 teacher episodes / 1,000 transitions per task/training seed. BC uses 500 updates of batch 256 at LR 1e-4. The primary KL coefficient is zero; optional KL diagnostics/ablation are retained without a superiority claim. KD+RL adds 1,000 SAC/HER transitions at 0.2 updates/transition. Adaptive-range QAT continuation is the main matched-online-budget control. BC compute and teacher pretraining make this unequal total compute; collection, validation and online transitions are reported separately.

## Experimental protocol and independence

The saved distillation study contains 102 policy evaluations / 10,200 held-out rollouts, across three teacher/training seeds. Each policy has 100 episodes at seeds 10,000,000–10,000,099; the same seeds are reused across policies and training seeds. There are 200 distinct task/seed identities, not 10,200 independent scenarios. This includes 7,800 initial rollouts and 2,400 corrected-QAT context rollouts. Deployment adds 6,900 B1 rollouts at seeds 12,000,000–12,000,099 using training seed 0, with 200 task/seed identities. The combined 17,100 rollouts span 400 task/seed identifiers, not a single pooled independent sample.

Teacher collection, validation and development seed offsets are 7M, 8M and 9M; deployment development starts at 11M. Numeric seed separation and frozen hashes pass audit. They do not prove perfect distributional independence or eliminate all researcher choices. Historical Phase 4 episodes use different evaluation conditions and budgets and must not be pooled as paired held-out controls. Source revisions marked dirty in historical metadata prevent reconstruction from that commit hash alone; frozen artifacts, configurations and current compatible code are required.

## Precision limits and QAT recovery

Corrected Phase 4 means over three seeds: Reach W4A4 PTQ 88.0%, fine-tune 100.0% and scratch 99.0%. Push W4A4 PTQ 20.7%, fine-tune 38.7% and scratch 74.0%; at W5A5, Push scratch reaches 98.7%. Below these widths the method/task trade-off worsens rather than following a universal bit threshold. The complete precision tables and individual seeds are retained, including unfavorable cases. Reach baseline training is 30,000 transitions and Push 1,000,000; fine-tune and scratch budgets differ, so these curves do not isolate training method at equal total cost.

## Distillation and RL post-training

FetchReach W3A3: PTQ 40.7%; QAT continuation 40.3%; KD 41.3%; KD + RL 32.3%.

FetchReach W4A4: PTQ 88.7%; QAT continuation 96.3%; KD 92.0%; KD + RL 98.3%.

FetchPush W4A4: PTQ 24.3%; QAT continuation 21.7%; KD 22.7%; KD + RL 26.7%.

FetchPush W5A5: PTQ 86.7%; QAT continuation 91.0%; KD 83.7%; KD + RL 87.7%.

KD+RL helps selected settings and harms others. Reach 3-bit deterioration is a substantive negative finding. A 1,000-transition continuation does not establish eventual convergence limits; it does establish that the tested recipe is not uniformly superior. Teacher/student validation action discrepancy and task success are different metrics. Lower imitation MSE is not guaranteed to improve nonlinear closed-loop control.

## Statistics and comparison limits

Plot points show seed means or individual seed outcomes as captioned. Episode Wilson intervals condition on one frozen policy; they do not include training uncertainty. Saved bootstrap intervals over three training seeds are descriptive and unstable. Degenerate all-success bootstrap intervals do not prove zero failure probability. Paired seed differences preserve common-seed structure but do not make the whole campaign independent. The audit recalculates saved means, standard deviations, Wilson intervals, seed-bootstrap intervals and paired contrasts. No causal or statistical significance claim is inferred from three timing repetitions or three training seeds.

## Exactly which precision executes

Weight storage precision, activation operand precision, dot-product arithmetic and accumulation are distinct. PyTorch/ONNX integer exports preserve trained ≤8-bit grids in INT8 containers; dot products accumulate INT32, then scaling/bias/nonlinear operations use FP32 (Torch unsigned-8 offset correction also uses an INT64 buffer). A four-bit grid in an eight-bit container executes INT8, not INT4 arithmetic.

ONNX packed W4 accuracy_level=0 uses FP32 activations and execution-time unpack/dequantization. Matching ORT 1.32.0 source and saved local stack samples identify FP32 FMA at batch 1 and tiled dequantization followed by FP32 SGEMM at batch 64. MLX consumes packed W4 with FP32 activations; its ISA was not verified. The storage-only packed control expands to FP32 on load. ORT FP16 profiles show FP32 FusedGemm plus casts; half-sized files do not prove FP16 arithmetic. Core ML CPU_ONLY W4 is new weight-only PTQ with floating-point computation and does not transfer the original QAT scheme. Internal promotions/accumulation can remain opaque.

## Hardware benchmarks and storage

Apple M5 arm64, macOS 26.5, 16 GiB unified memory. The 168,300 steady timed calls use 100 warmups, 3 randomized process repetitions × 300 calls at batches 1/8/64 (Core ML B1 only). ONNX intra/inter-op threads are one; PyTorch intra-op is one, inter-op default; GPU/Core ML scheduling is runtime-controlled. Synchronized NumPy-to-NumPy boundaries include dispatch and relevant transfers. Cold imports/load/first action and normalization+inference are separate from warm inference; MuJoCo simulation is separately measured. Compiler/file caches are not forcibly cleared and thermal/OS equivalence is not proven.

ONNX INT8 package reductions are 3.59–3.69×; packed W4 5.24–5.73× versus slim same-source/same-runtime FP32. Package bytes include required model/weight files and descriptors; encoded weights are separately recorded. Resident tensor estimates omit opaque allocator/prepacking buffers; RSS includes libraries/caches/shared pages. No system-memory reduction or energy saving is established by these storage ratios.

## Latency findings and mechanism evidence

The primary QAT4 Reach/Push FP32 medians are 8.209/10.875 µs versus INT8 8.791/11.5205 µs; supplemental controls reverse ordering: FP32 9.167/11.542 µs versus INT8 8.292/11.042 µs. Thus no dependable B1 low-bit win is demonstrated. Supplemental packed W4 takes 12.417/19.833 µs. B8 INT8 helps by about 1.13–1.28× over its same-group FP32 control, but at B64 it loses the advantage. Throughput is batch divided by mean latency, not reciprocal median.

Measured graph evidence: Reach QAT4 FP32/INT8/W4 executes 15/27/18 CPU nodes; Push 20/36/24. INT8 adds casts, scaling and explicit elementwise work while FP32 fuses GEMM/bias/activation. INT4 execution-time dequantization is established. Tiny input/output dimensions and fixed runtime overhead plausibly reduce arithmetic benefits. Cache residency and bandwidth bottlenecks were not measured. First-call profiler durations and statistical stack samples cannot allocate percentages of steady latency to these causes. These conclusions are specific to small MLPs and the tested host boundary, not large models or fully device-resident multi-robot workloads.

## Closed-loop exports and prominent regression

Faithful integer/packed exports generally track their own source checkpoints: Reach QAT4 stays at 100%, Push QAT4 reference and ONNX W4 at 61%; MLX W4 at 62% is a single paired gain, not evidence of better policy quality. Push QAT5 and QAT8 references are 97% and 100%. These source differences are training effects, not pure backend comparisons.

Core ML W4 Push is not a task-preserving replacement: 100% → 87% success, 13 paired losses and zero wins. Mean final distance increases from 0.02190 to 0.04257 m. Its 81.90 KiB package is 6.80× smaller, but 33.21 µs B1 median is essentially unchanged from Core ML FP32 33.583 µs and slower than optimized ONNX FP32. Reach W4 retains 100% success despite substantial action error; task success alone does not establish numerical parity. FP16 can cross quantizer thresholds and remains an approximation.

## Representative demonstrations

Three new fixed demonstrations use the first held-out seed for Reach KD and Push ONNX W4, plus the lowest saved Core ML W4 failure seed. Each comparison uses matched resets. Selection rules, paths and outcomes are in assets/v1/media_manifest.json. The failure clip is intentionally illustrative, not a random sample. Six rendering trajectories are excluded from study counts and statistics. Existing PTQ/QAT videos remain supporting historical demonstrations, whose original seed provenance is less explicit; they are not new matched quantitative evidence.

## Reproducibility and validation

Start with the locked Python 3.12 environment; install CPU/dev dependencies and the optional deployment group on supported platforms. The read-only artifact audit rechecks scientific arithmetic and hashes without running policies. The integrated pytest suite validates small training/resume, quantization, normalization, evaluation and export contracts; it is a release gate, not a repeat of the research campaign. See docs/v1/REPRODUCIBILITY.md and results/v1_release/VALIDATION.md for exact commands, actual integrated counts, skips and failed sandbox attempt. Original distillation/deployment reports remain supporting artifacts.

The public source repository does not include all ignored checkpoints/datasets. The local artifact manifest lists exact files, sizes and SHA-256 hashes; the representative bundle is available at https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0 with pinned archive and member checksums. A fresh clone alone cannot reproduce trained-policy results without those assets. Full training, deployment benchmarks and media rendering are separate optional workflows, never part of the read-only gate.

## Limitations, conclusions and future work

This is a bounded empirical investigation, not a novel state-of-the-art algorithm. Three training seeds, short continuation budgets, reused episode seeds and seed-0 deployment limit generality. Historical signed/unsigned grids and unequal training budgets require explicit labels. No physical robot, embedded integer accelerator, energy instrumentation or Neural Engine deployment was tested. CUDA and Linux rendering were not validated by the Mac gate. Core ML conversion exceeds the converter’s tested Torch range; existing load/parity/rollout evidence is narrower than universal compatibility.

QAT improves low-bit numerical robustness in a task-dependent way. KD+RL is mixed. Compressed storage can be useful without faster inference or proportional runtime-memory savings. The measured low-latency default is optimized ONNX FP32. V1 scientific scope is finished. Possible V2 work includes physical control, embedded targets and device-resident execution, but none is implemented or promised by this release.

## References and provenance

SAC: Haarnoja et al. (2018), https://proceedings.mlr.press/v80/haarnoja18b.html
HER: Andrychowicz et al. (2017), https://arxiv.org/abs/1707.01495
Integer quantization background: Jacob et al. (2018), https://arxiv.org/abs/1712.05877
These methods are background, not novelty claims. Backend-specific evidence and version-pinned ORT source/license are preserved in results/deployment_report/analysis/source/. MIT project license and legitimate third-party acknowledgments remain intact. This report is derived from scientific_audit.json, the recorded CSVs and frozen manifests; no unsupported values are inserted into comparison tables.

## Verified comparison figures

![Corrected unsigned-grid Phase 4: 3 training seeds × 100 evaluation episodes per policy. Bands are descriptive seed-bootstrap intervals, not proof of significance. Fine-tune and scratch training budgets differ; source: phase4_*_sweep*.csv.](figures/precision_methods.png)

Corrected unsigned-grid Phase 4: 3 training seeds × 100 evaluation episodes per policy. Bands are descriptive seed-bootstrap intervals, not proof of significance. Fine-tune and scratch training budgets differ; source: phase4_*_sweep*.csv.

![Fixed-budget comparison: 3 seeds × 100 held-out episodes per point. Dots include individual seeds; whiskers are seed-bootstrap intervals with only three seeds. KD adds offline compute; QAT and KD+RL each add 1,000 online transitions.](figures/distillation_methods.png)

Fixed-budget comparison: 3 seeds × 100 held-out episodes per point. Dots include individual seeds; whiskers are seed-bootstrap intervals with only three seeds. KD adds offline compute; QAT and KD+RL each add 1,000 online transitions.

![Each dot is a frozen policy; x includes teacher pretraining and training collection as recorded, excludes validation and offline BC compute. Different bits/methods/budgets are not a controlled causal budget experiment. Source: heldout/per_seed.csv.](figures/training_budget.png)

Each dot is a frozen policy; x includes teacher pretraining and training collection as recorded, excludes validation and offline BC compute. Different bits/methods/budgets are not a controlled causal budget experiment. Source: heldout/per_seed.csv.

![Means across available training seeds; development trajectories, not held-out scores or convergence guarantees. Existing fixed-budget online logs; teacher pretraining and BC costs are excluded from this x axis.](figures/learning_curves.png)

Means across available training seeds; development trajectories, not held-out scores or convergence guarantees. Existing fixed-budget online logs; teacher pretraining and BC costs are excluded from this x axis.

![Policy-specific observation normalization is applied to the same validation raw states/goals; 3-seed mean. This validation discrepancy is distinct from closed-loop success and deployed-trajectory action MSE.](figures/action_discrepancy.png)

Policy-specific observation normalization is applied to the same validation raw states/goals; 3-seed mean. This validation discrepancy is distinct from closed-loop success and deployed-trajectory action MSE.

![Supplemental ONNX group only; same source policy and CPU runtime. W4 storage dequantizes to FP32 arithmetic. Package bytes are not resident memory. Latency dots are 3 repeat medians, not confidence intervals; each repeat contains 300 timed calls after warmup.](figures/serialized_footprint.png)

Supplemental ONNX group only; same source policy and CPU runtime. W4 storage dequantizes to FP32 arithmetic. Package bytes are not resident memory. Latency dots are 3 repeat medians, not confidence intervals; each repeat contains 300 timed calls after warmup.

![Supplemental ONNX group only; same source policy and CPU runtime. W4 storage dequantizes to FP32 arithmetic. Package bytes are not resident memory. Latency dots are 3 repeat medians, not confidence intervals; each repeat contains 300 timed calls after warmup.](figures/batch1_latency.png)

Supplemental ONNX group only; same source policy and CPU runtime. W4 storage dequantizes to FP32 arithmetic. Package bytes are not resident memory. Latency dots are 3 repeat medians, not confidence intervals; each repeat contains 300 timed calls after warmup.

![Supplemental ONNX group; 900 calls per configuration pooled from 3 repeats. Throughput is batch / mean latency, not inverse median. Batch-size plot is not evidence of batched closed-loop task performance.](figures/batch_sensitivity.png)

Supplemental ONNX group; 900 calls per configuration pooled from 3 repeats. Throughput is batch / mean latency, not inverse median. Batch-size plot is not evidence of batched closed-loop task performance.

![Supplemental ONNX group; 900 calls per configuration pooled from 3 repeats. Throughput is batch / mean latency, not inverse median. Batch-size plot is not evidence of batched closed-loop task performance.](figures/throughput.png)

Supplemental ONNX group; 900 calls per configuration pooled from 3 repeats. Throughput is batch / mean latency, not inverse median. Batch-size plot is not evidence of batched closed-loop task performance.

![All 69 export/control rows, each 100 matched held-out episodes; duplicate timing-group controls remain visible. Points below the diagonal lose success. Core ML W4 Push is 87% versus 100%; task parity does not imply action parity.](figures/export_task_parity.png)

All 69 export/control rows, each 100 matched held-out episodes; duplicate timing-group controls remain visible. Points below the diagonal lose success. Core ML W4 Push is 87% versus 100%; task parity does not imply action parity.

![FP32 source checkpoints only; 100 paired held-out episodes per export. Color denotes serialized weight bits, not arithmetic. Backend-specific files and metadata differ. Core ML W4 is separately labeled new PTQ; full exact byte/latency/parity tables retain all sources and runtimes.](figures/storage_task_tradeoff.png)

FP32 source checkpoints only; 100 paired held-out episodes per export. Color denotes serialized weight bits, not arithmetic. Backend-specific files and metadata differ. Core ML W4 is separately labeled new PTQ; full exact byte/latency/parity tables retain all sources and runtimes.

## Interactive data sources

Exact tables are available in `results_summary.json` and the standalone HTML selectors. Supporting reports: `../distillation_v1/heldout/REPORT.md` and `../deployment_report/REPORT.md`.
