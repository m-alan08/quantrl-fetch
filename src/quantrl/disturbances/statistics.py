"""Uncertainty for results pooled over training seeds."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def hierarchical_bootstrap_interval(
    groups: Sequence[np.ndarray],
    resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Two-level percentile bootstrap of the pooled mean.

    Each resample draws training seeds (groups) with replacement and then, independently for
    every drawn seed, its episodes with replacement. With 3 training seeds the outer level is
    coarse; the interval is a rough description of seed-plus-episode variability, not a test.
    For a paired difference, pass per-episode differences (condition minus baseline on the
    same episode seed): resampling an episode then resamples the pair.
    """
    groups = [np.asarray(group, dtype=float) for group in groups]
    if not groups or all(group.size == 0 for group in groups):
        return float("nan"), float("nan")
    count = len(groups)
    sums = np.zeros((count, resamples, count))
    sizes = np.array([group.size for group in groups], dtype=float)
    for index, group in enumerate(groups):
        if group.size:
            picks = rng.integers(0, group.size, size=(resamples, count, group.size))
            sums[index] = group[picks].sum(axis=-1)
    chosen = rng.integers(0, count, size=(resamples, count))
    rows = np.arange(resamples)[:, None]
    slots = np.arange(count)[None, :]
    total = sums[chosen, rows, slots].sum(axis=1)
    weight = sizes[chosen].sum(axis=1)
    valid = weight > 0
    means = total[valid] / weight[valid]
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)
