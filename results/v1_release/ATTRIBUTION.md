# Attribution and history verification

The proposed release history was inspected for unwanted automated Claude/Codex
co-author trailers, author/committer identities and commit-message branding. Current
tracked/proposed text and all reachable historical blobs were scanned separately.
Machine-readable details and exact signed-commit IDs: `attribution_audit.json`.

No unwanted automated authorship metadata was found in the proposed ancestry;
**no history rewrite was necessary or performed**. Thus attribution-only tree
comparisons are inapplicable: original commits and trees remain exactly the same.
Five existing signed commits retain their IDs/signature bytes. Local GPG is absent,
so signature cryptographic validity was not independently checked. A hypothetical
rewrite would change descendant IDs and invalidate their old signatures; avoiding
an unnecessary rewrite preserves them.

Human authors and legitimate GitHub platform committer metadata remain unchanged.
Project MIT copyright, upstream ONNX Runtime MIT license/copyright, dependency names
and SAC/HER/quantization scientific references are required or legitimate attribution.
No human authorship was invented, and removing presentation clutter is not a claim
that automated development tools were never used.

Unnecessary current narrative branch branding was replaced with research-stage
language. One original immutable audit artifact, `results/distillation_v1/audit.json`,
retains historical source-branch identifiers. Those are provenance metadata rather
than co-authorship or promotion; retaining the exact original artifact protects its
hash and recovery chain. Historical Git blobs also retain superseded branch-reference
prose. They do not contain unwanted automated authorship trailers and were not
rewritten to alter historical file content. The original research branches and backup
refs are local recovery material, not proposed publication refs.

The scanner itself and this verification report necessarily name the prohibited
patterns to make the audit reviewable. No agent-specific configuration was added to
public project configuration. A local-only `.git/hooks/commit-msg` rejects automated
Claude/Codex co-author trailers and accepts human co-authors and scientific references;
six positive/negative fixtures passed, including a human sharing a first name and
a legitimate institutional affiliation. Hooks do not travel in a clone and do not
replace final release review.

Common credential/private-key pattern scanning reports no hits. This is a bounded
scan, not a guarantee against every possible secret. The full local backup includes
ignored/private environment material and must not be published wholesale.
