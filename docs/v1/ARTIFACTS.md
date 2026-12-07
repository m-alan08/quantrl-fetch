# V1 representative release artifacts

Download from https://github.com/m-alan08/quantrl-fetch/releases/tag/v1.0.0.
The repository's `results/v1_release/representative_bundle.json` pins the archive URL,
byte count, SHA-256 and every member hash. `scripts/download_v1_artifacts.py` downloads,
verifies and safely restores the package without credentials.

## Rights and contents

The representative archive contains this project's trained actor checkpoints,
project-generated simulated teacher trajectories, normalization/input arrays and
selected ONNX/Core ML actor exports. These project-generated artifacts are distributed
under the accompanying project MIT license. They contain no third-party pretrained
models, robot meshes/scenes, framework distributions, caches or private backups.
Framework and simulator dependencies retain their own licenses and must be installed
separately. The vendored ONNX Runtime source evidence in the repository retains its
upstream MIT license and copyright. Human authorship and methodological citations
remain intact.

The reviewed original archive is unchanged: 25,797,810 bytes, 48 files,
SHA-256 `6763dbe3ec04d92b5a36639b4d33c90ac205ad991d0783748cbdc701ce31e5bd`.
Checkpoint/dataset strings and exported JSON/model metadata were inspected for
absolute home/private paths and unwanted attribution; no matches were found. Common
secret-pattern checks pass. The reports and videos contain relative artifact paths
and fixed simulation seed labels. Historical raw diagnostics in Git retain machine
paths as provenance; they are not included in the representative archive.

## Verification scope

The package supports six representative FP32/KD/KD+RL checkpoint loads, exact
preprocessing comparison and fixed-input ONNX W4 numerical parity for both tasks.
It does not contain every original checkpoint or reproduce every training sweep.
The 158-checkpoint and 2,677-original-file audits require the complete local research
set. Lightweight verification is not independent full experimental reproduction.
No energy saving, dependable batch-1 speedup or physical robot deployment is claimed.

Torch checkpoint serialization must only be loaded from a trusted, checksum-verified
source. The downloader rejects extra/unsafe members and differing existing files.
Use a fresh clone for the documented representative procedure.
