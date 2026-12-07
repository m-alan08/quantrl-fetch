# V1 final handoff

Historical pre-publication record. Publication was subsequently approved; current
release status and assets: https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0.

**READY for publication approval.** V1 scientific scope is finished; no known
release-critical correctness issue remains. The local candidate and prepared local
artifact package await explicit approval for hosting, remote integration and release.
No public action, main merge, release tag or website update has occurred.

## Integration and recovery

Integration branch: `release/v1-integration`. The completed source tips are:

- Distillation: `6a13740d057be0d1bfd6147c52bce67ca5dce4b1`.
- Deployment: `a6268dc67537b8464cdec57cf3abd09bc925c24c`.
- Main remains `d9fcb67897adca48b1367e837ffcb0f381bc77df`.

Distillation is already an exact ancestor of deployment. Creating the release branch
from deployment integrates both completed stages without a divergent merge, duplicated
commits or shared-code conflict. Quantization, SAC/HER, normalization, checkpoint and
training semantics remain intact. No ongoing experiment branch was merged.
`results/v1_release/integration.json` records ancestry and protected original tips.

`79364c2` commits the independent audit, consolidated reports, figures, media, regression
tests and reproduction/package tooling. The following documentation/closure commit
contains this handoff. Resolve the final candidate hash with:

```sh
git log -1 --format='%H %s'
git log -1 --format='%H %s' -- docs/v1/HANDOFF.md
```

Both source branches are preserved. A complete local recovery copy is in the sibling
`quantrl-v1-recovery-20261207/` directory outside this repository. It includes the
original `.git`, ignored/untracked files, virtual environment, all original refs,
36,211 verified file entries, SHA-256 ledger, and verified `all-refs.bundle`.
The private absolute path is supplied in the chat handoff. Never publish that full
copy: it contains local environment/recovery material unrelated to public artifacts.

## Verified findings

Corrected historical Phase 4: Reach W4A4 PTQ 88.0%, QAT fine-tune 100%; Push W5A5
PTQ 86.7%, scratch 98.7%. These three-seed comparisons have different method budgets.
The later held-out KD/RL study uses separate seeds and controls. KD+RL does not
consistently beat QAT: Reach W3A3 falls to 32.3% versus adaptive QAT 40.3%, while
Reach W4A4 reaches 98.3% versus 96.3%. Push results remain mixed. Offline BC cost
is additional to the matched 1,000 online transitions.

ONNX INT8 packages shrink 3.59–3.69×; ONNX W4 5.24–5.73×. No dependable B1
speedup over optimized ONNX FP32 is shown on Apple M5. INT8 executes integer dots
with INT32 accumulation plus floating-point conversions/elementwise work. Sampled
ORT 1.32.0 W4 dequantizes for FP32 FMA/SGEMM during execution. Packed file precision
does not imply arithmetic precision, allocator/RSS savings or latency improvement.
B8 INT8 helps in these measurements; B64 loses that advantage.

**Core ML W4 Push degrades from 100% to 87% held-out success**, despite 6.80× package
compression. It is new weight-only PTQ, not faithful QAT transfer. Mean final error
rises from 0.02190 to 0.04257 m. The main reports and README make this prominent.

The 17,100 held-out rollouts reuse 400 distinct `(task, episode seed)` identifiers
across policies/training seeds/backends, not 17,100 independent scenarios. Identifier
uniqueness does not itself establish independence. Three-seed/bootstrap and
seed-0-deployment restrictions are retained. Raw inference calls total 168,300;
MuJoCo stepping is measured separately.

## Validation and integrity

One complete integrated run: **373 passed, 18 skipped, zero failures**, 12 TorchScript
deprecation warnings. Skips: 6 intentionally unsupported precision combinations,
10 unavailable CUDA cases, 2 Linux-only render cases. Metal parity ran. Repository
Ruff lint/format and mypy pass; report/analysis regressions and actual embedded JS
selectors pass. The failed sandbox attempt is retained, not concealed.

Read-only scientific audit: 3,248 successful checks, including means, intervals,
paired contrasts, raw timing quantiles, throughput and frozen hashes. All **2,677
original artifact files**, including all **158 original checkpoints**, datasets,
exports and raw measurements remain hash-identical. Six representative FP32/KD/RL
actors load; fixed first-32-input ONNX W4 parity and preprocessing checks pass for
both tasks. These are bounded validation, not independent retraining/re-evaluation.

Three new matched media clips render six fixed illustrative trajectories, excluded
from study counts. Two historical PTQ/QAT clips remain labeled historical. Eleven
PNG/SVG figure pairs and all five videos are embedded in the standalone HTML.

## Attribution and secret-pattern audit

Proposed ancestry messages/author/committer metadata, current public text and all
reachable historical blobs were scanned. No unwanted automated authorship/trailer
was found, so no history rewrite occurred; original commit trees and five signed
commit IDs/signature bytes are intact. GPG was unavailable for cryptographic checking.
Legitimate human authors, GitHub platform metadata, MIT licenses and scientific
references remain. Unnecessary current branch branding was removed.

One original immutable audit retains historical source-branch identifiers as
provenance; historical blobs retain superseded branch-reference text. The attribution
report/scanner explicitly names audit patterns. These exceptions are explained in
`results/v1_release/ATTRIBUTION.md`; they are not co-author branding. The local-only
commit-message hook rejects automated trailers while preserving human collaborators
and required references. No internal agent-prevention configuration was added to
public project settings. Common secret-pattern scans found no hits; this is not a
universal guarantee. The final metadata commit is checked read-only after commit;
the saved audit snapshot records its exact `scanned_head` rather than claiming a
self-referential embedded final hash.

## Artifact index

- [Standalone consolidated report](../../results/v1_release/REPORT.html).
- [Comprehensive Markdown report](../../results/v1_release/REPORT.md).
- [Machine-readable results](../../results/v1_release/results_summary.json).
- [Scientific audit](../../results/v1_release/scientific_audit.json).
- [Integrated validation](../../results/v1_release/VALIDATION.md) and
  [complete test log](../../results/v1_release/integrated_tests.txt).
- [Attribution report](../../results/v1_release/ATTRIBUTION.md) and
  [machine-readable scan](../../results/v1_release/attribution_audit.json).
- [Artifact manifest/checksums](../../results/v1_release/artifact_manifest.json),
  [integrity gate](../../results/v1_release/artifact_integrity.json), and
  [representative archive/member checksums](../../results/v1_release/representative_bundle.json).
- [Research figures](../../results/v1_release/figures/) and
  [media selection manifest](../../assets/v1/media_manifest.json).
- [Preserved distillation report](../../results/distillation_v1/heldout/REPORT.html),
  [deployment report](../../results/deployment_report/REPORT.html), and
  [historical research notes](../RESEARCH_HISTORY.md).
- [Reproduction guide](REPRODUCIBILITY.md), [draft release notes](RELEASE_NOTES.md),
  [portfolio/resume/abstract/media suggestions](PORTFOLIO.md), and
  [release checklist](RELEASE_CHECKLIST.md).

The local `v1-representative-artifacts.tar.gz` beside the backup is 25,797,810 bytes
with 48 member files; its exact archive SHA-256 is in the package manifest. The
full original artifact set remains in ignored `runs/` and tracked `results/`.
Raw results are retained; caches, environments and large datasets are not added to Git.

## Reproduction and publication boundary

```sh
uv sync --locked --python 3.12 --group deployment
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/pytest tests/test_v1_release.py tests/test_deployment_analysis.py -q
MPLCONFIGDIR=/tmp/quantrl-matplotlib .venv/bin/python scripts/report_v1.py
node scripts/verify_v1_html.cjs
# Requires the supplied representative artifact package:
.venv/bin/python scripts/verify_v1.py --manifest results/v1_release/representative_bundle.json --smoke
# Requires the complete original local artifact set:
.venv/bin/python scripts/audit_v1.py
.venv/bin/python scripts/verify_v1.py
# Read-only final attribution check, leaving tracked audit snapshots unchanged:
.venv/bin/python scripts/audit_release.py --check-only
```

A fresh clone alone does not contain ignored policy assets. Approve their distribution,
publish only the prepared package through the chosen channel, add its approved URL,
and verify a clean-checkout download/hash gate. Then approve remote push/integration,
hosted CI, version/tag/release and any website change separately. No new scientific
campaign is needed. Limitations include unequal historical budgets, only three seeds,
short RL continuation, dirty historical source metadata, opaque backend internals,
thermal/OS noise, and untested CUDA/Linux/other-hardware portability. Historical
per-policy intervals with missing raw episodes cannot all be reconstructed. No energy,
Neural Engine, embedded or physical robot claim is supported. V1 now waits for approval.
