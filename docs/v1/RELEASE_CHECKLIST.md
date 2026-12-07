# V1 release-readiness checklist

Historical pre-publication record. Publication was subsequently approved; current
release status and assets: https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0.

**READY for publication approval**, with no known release-critical correctness blocker.
This verdict applies to the prepared local candidate and accompanying local artifact
package; nothing has been pushed, tagged, merged into main or published.

## Completed local gates

- [x] Full verified external recovery copy, all original refs and Git bundle.
- [x] Completed source tips recorded; original research branches preserved.
- [x] Professional integration branch; ancestry includes both completed stages.
- [x] Shared quantization/SAC/HER/normalization/evaluation code retained without conflicts.
- [x] Independent scientific arithmetic/provenance audit with limitations disclosed.
- [x] Original checkpoints, datasets, exports and experimental files hash-identical.
- [x] Distillation negative results and Core ML W4 Push regression prominent.
- [x] Storage, runtime memory, operand/arithmetic/accumulation precision and latency separated.
- [x] Standalone HTML/Markdown, machine-readable results, eleven figure pairs and media.
- [x] README, reproduction workflows, expected tolerances and artifact locations.
- [x] Actual integrated tests and all configured static checks pass; skips explained.
- [x] Representative load/preprocessing/parity and report-selector checks pass.
- [x] Local representative artifact archive prepared and checksummed; not put in Git.
- [x] Proposed history metadata and public tracked/proposed text scanned; no unwanted
      automated authorship found. Legitimate licenses/provenance retained.
- [x] Local-only trailer safeguard installed and checked; no unnecessary rewrite.
- [x] Draft release notes and website/resume/abstract materials prepared.

## Remaining publication steps — require explicit authorization

1. Review the local integration commits and scientific limitations in the handoff.
2. Approve representative model/dataset/export distribution and choose a hosting
   location. Upload the prepared archive only after approval; add the approved URL
   to reproduction instructions and verify retrieval/checksums from a clean checkout.
3. Approve remote push and the intended main/release integration strategy. Keep local
   recovery refs/backups private; do not publish all refs or the full recovery copy.
4. Run hosted CI after an approved push and review platform-specific outcomes.
5. Approve a final version/tag and GitHub release, then attach the verified assets
   and reviewed release notes. No public tag or release currently exists.
6. Separately approve any personal website update; no website was modified here.

Artifact hosting and clean-checkout download verification are publication tasks, not
evidence of currently hosted reproducibility. No new scientific campaign is required.
V1 is finished and should wait for those approvals. V2 has not begun.
