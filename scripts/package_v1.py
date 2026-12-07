#!/usr/bin/env python3
"""Package existing representative artifacts locally; never upload or retrain."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from audit_v1 import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = []
    for task in ["reach", "push"]:
        candidates.extend(
            [
                Path(f"runs/fetch_{task}_fp32_seed0/checkpoint.pt"),
                Path(f"runs/distillation_v1/{task}_seed0/train.pt"),
                Path(f"runs/distillation_v1/{task}_seed0/validation.pt"),
            ]
        )
        for suffix in ["bc/checkpoint.pt", "kd_rl_seed0/checkpoint.pt"]:
            candidates.append(Path(f"runs/distillation_v1/{task}_seed0/w4") / suffix)
        for root in [
            Path(f"runs/deployment_ort4/{task}_qat4"),
            Path(f"runs/deployment_m5/{task}_fp32/coreml_w4"),
        ]:
            candidates.extend(p for p in root.rglob("*") if p.is_file())
    candidates.extend(
        [
            Path("runs/v2/fetch_reach_fp32_qat_finetune_w4a4_seed0/checkpoint.pt"),
            Path("runs/v2/fetch_push_fp32_qat_scratch_w4a4_seed0/checkpoint.pt"),
        ]
    )
    files = sorted(set(candidates))
    manifest = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for p in files]
    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing artifact package")
    with tarfile.open(args.output, "w:gz") as archive:
        for p in files:
            archive.add(p, arcname=str(p), recursive=False)
    with tarfile.open(args.output, "r:gz") as archive:
        for r in manifest:
            stream = archive.extractfile(r["path"])
            assert stream is not None
            digest = hashlib.sha256()
            while block := stream.read(4 * 1024 * 1024):
                digest.update(block)
            assert digest.hexdigest() == r["sha256"]
    result = {
        "archive_name": args.output.name,
        "archive_bytes": args.output.stat().st_size,
        "archive_sha256": sha(args.output),
        "member_hashes_verified": True,
        "publication": "local only; external hosting requires approval",
        "files": manifest,
    }
    Path("results/v1_release/representative_bundle.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(f"Verified {len(files)} members; {args.output.stat().st_size} archive bytes")


if __name__ == "__main__":
    main()
