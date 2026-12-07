"""Safety and integrity regression checks for representative release restoration."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_v1_artifacts.py"


def loader():
    # Script-local imports mirror direct CLI execution.
    import sys

    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec = importlib.util.spec_from_file_location("release_download", SCRIPT)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def bundle(tmp_path, name="runs/example.bin"):
    payload = b"trusted representative bytes"
    archive = tmp_path / "asset.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        entry = tarfile.TarInfo(name)
        entry.size = len(payload)
        stream.addfile(entry, io.BytesIO(payload))
    manifest = {
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": [
            {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        ],
    }
    return archive, manifest, payload


def test_restore_verifies_and_is_idempotent_without_overwriting(tmp_path):
    module = loader()
    archive, manifest, payload = bundle(tmp_path)
    root = tmp_path / "checkout"
    root.mkdir()
    assert module.restore(archive, manifest, root) == 1
    assert (root / "runs/example.bin").read_bytes() == payload
    assert module.restore(archive, manifest, root) == 1
    (root / "runs/example.bin").write_bytes(b"original experiment")
    with pytest.raises(ValueError, match="overwrite"):
        module.restore(archive, manifest, root)
    assert (root / "runs/example.bin").read_bytes() == b"original experiment"


@pytest.mark.parametrize("problem", ["checksum", "traversal"])
def test_restore_rejects_untrusted_or_unsafe_archive(tmp_path, problem):
    module = loader()
    archive, manifest, _ = bundle(
        tmp_path, "../escape" if problem == "traversal" else "runs/example.bin"
    )
    if problem == "checksum":
        manifest["archive_sha256"] = "0" * 64
    root = tmp_path / "checkout"
    root.mkdir()
    with pytest.raises(ValueError):
        module.restore(archive, manifest, root)
    assert not list(root.iterdir())
    assert not (tmp_path / "escape").exists()
