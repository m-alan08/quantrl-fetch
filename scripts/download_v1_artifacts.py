#!/usr/bin/env python3
"""Download pinned representative release assets and restore verified members safely."""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from audit_v1 import sha


def restore(archive: Path, manifest: dict, root: Path) -> int:
    """Validate every member before installing files; never overwrite differing artifacts."""
    if (
        archive.stat().st_size != manifest["archive_bytes"]
        or sha(archive) != manifest["archive_sha256"]
    ):
        raise ValueError("Archive size or SHA-256 mismatch")
    root = root.resolve()
    expected = {r["path"]: r for r in manifest["files"]}
    with tempfile.TemporaryDirectory(prefix="quantrl-v1-") as temporary:
        staged = Path(temporary)
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            if len(members) != len(expected) or {m.name for m in members} != set(expected):
                raise ValueError("Unexpected, duplicate or missing archive members")
            for member in members:
                relative = Path(member.name)
                target = (root / relative).resolve()
                if (
                    not member.isfile()
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or not target.is_relative_to(root)
                ):
                    raise ValueError("Unsafe archive member")
                entry = expected[member.name]
                if member.size != entry["bytes"]:
                    raise ValueError("Member size mismatch")
                source = bundle.extractfile(member)
                if source is None:
                    raise ValueError("Unreadable member")
                file = staged / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                with source, file.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                if sha(file) != entry["sha256"]:
                    raise ValueError("Member SHA-256 mismatch")
                if target.exists() and (not target.is_file() or sha(target) != entry["sha256"]):
                    raise ValueError(f"Refusing to overwrite a different artifact: {relative}")
        for name in expected:
            destination = root / name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(staged / name, destination)
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("results/v1_release/representative_bundle.json")
    )
    parser.add_argument("--archive", type=Path, help="Use an already downloaded archive")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    archive = args.archive
    if archive is None:
        archive = Path("runs/release-assets") / manifest["archive_name"]
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            url = manifest["archive_url"]
            if not url.startswith("https://github.com/"):
                raise ValueError("Expected public HTTPS GitHub release URL")
            temporary = archive.with_suffix(".part")
            try:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "quantrl-fetch-v1-verifier"}
                )
                total = 0
                with (
                    urllib.request.urlopen(request, timeout=120) as source,
                    temporary.open("wb") as target,
                ):
                    while block := source.read(1024 * 1024):
                        total += len(block)
                        if total > manifest["archive_bytes"]:
                            raise ValueError("Download exceeds pinned archive size")
                        target.write(block)
                if (
                    total != manifest["archive_bytes"]
                    or sha(temporary) != manifest["archive_sha256"]
                ):
                    raise ValueError("Downloaded archive failed checksum verification")
                temporary.replace(archive)
            finally:
                temporary.unlink(missing_ok=True)
    count = restore(archive, manifest, Path.cwd())
    print(f"PASS: archive SHA-256 and {count} member hashes; representative artifacts restored")


if __name__ == "__main__":
    main()
