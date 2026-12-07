from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from quantrl.envs.normalizer import GoalObservationNormalizer


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pack_nibbles(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer) or np.any((values < 0) | (values > 15)):
        raise ValueError("Nibble values must be integers in [0,15]")
    flat = values.astype(np.uint8).reshape(-1)
    if len(flat) % 2:
        flat = np.pad(flat, (0, 1))
    return flat[::2] | (flat[1::2] << 4)


def unpack_nibbles(packed: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    result = np.empty(len(packed) * 2, dtype=np.uint8)
    result[::2], result[1::2] = packed & 15, packed >> 4
    return result[: int(np.prod(shape))].reshape(shape)


def restore_normalizer(manifest: dict[str, Any]) -> GoalObservationNormalizer:
    dims = manifest["dimensions"]
    settings = manifest["normalizer_settings"]
    normalizer = GoalObservationNormalizer(
        dims["observation_dim"],
        dims["goal_dim"],
        manifest["normalizer"]["obs_clip"],
        settings["normalized_clip"],
        settings["eps"],
    )
    normalizer.load_state_dict(manifest["normalizer"])
    return normalizer


def read_bundle(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    manifest = json.loads((path / "manifest.json").read_text())
    if file_sha256(path / "weights.npz") != manifest["weights_sha256"]:
        raise ValueError("Deployed weights checksum mismatch")
    with np.load(path / "weights.npz", allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    return manifest, arrays
