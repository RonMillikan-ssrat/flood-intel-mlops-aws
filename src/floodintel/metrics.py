"""Segmentation metrics for binary water masks.

IoU here is always *pooled*: intersections and unions are summed over all pixels (and chips)
before dividing, as in the phase 1 notebooks. A per-chip mean IoU would weight a chip with
ten water pixels the same as one with a lake, which is not what the baseline numbers mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]


def iou(pred: BoolArray, truth: NDArray[np.integer], mask: BoolArray) -> float:
    """Pooled intersection-over-union of the water class.

    Args:
        pred: predicted water (True) per pixel.
        truth: label per pixel, 1 = water; any other value counts as not water.
        mask: pixels that take part (labelled and with valid input).

    Returns:
        IoU in [0, 1], or NaN when neither prediction nor truth has water inside the mask.
    """
    _check_shapes(pred, truth, mask)
    p = pred[mask]
    t = truth[mask] == 1
    union = int(np.logical_or(p, t).sum())
    if union == 0:
        return float("nan")
    return int(np.logical_and(p, t).sum()) / union


@dataclass(frozen=True)
class ChipCounts:
    """Per-chip intersection and union, so pooled IoU over any chip subset is a sum."""

    intersection: NDArray[np.int64]
    union: NDArray[np.int64]

    def pooled_iou(self, idx: NDArray[np.intp] | None = None) -> float:
        i = self.intersection if idx is None else self.intersection[idx]
        u = self.union if idx is None else self.union[idx]
        total = int(u.sum())
        return float("nan") if total == 0 else int(i.sum()) / total


def chip_counts(pred: BoolArray, truth: NDArray[np.integer], mask: BoolArray) -> ChipCounts:
    """Intersection and union per chip for stacks shaped (chips, H, W)."""
    _check_shapes(pred, truth, mask)
    if pred.ndim != 3:
        raise ValueError(f"expected (chips, H, W), got shape {pred.shape}")
    t = (truth == 1) & mask
    p = pred & mask
    return ChipCounts(
        intersection=(p & t).sum(axis=(1, 2)).astype(np.int64),
        union=(p | t).sum(axis=(1, 2)).astype(np.int64),
    )


@dataclass(frozen=True)
class BootstrapResult:
    diff: float
    ci_low: float
    ci_high: float
    p_not_better: float  # share of resamples where a - b <= 0


def bootstrap_iou_diff(
    a: ChipCounts, b: ChipCounts, n_resamples: int = 2000, seed: int = 1, level: float = 0.95
) -> BootstrapResult:
    """IoU(a) - IoU(b) with a percentile interval from resampling chips with replacement.

    Pixels inside a chip are strongly correlated, so chips (not pixels) are the resampling unit.
    Both methods are evaluated on the same resampled chips, which keeps the comparison paired.
    """
    n = len(a.intersection)
    if len(b.intersection) != n:
        raise ValueError("both methods must be scored on the same chips")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for k in range(n_resamples):
        s = rng.integers(0, n, n)
        diffs[k] = a.pooled_iou(s) - b.pooled_iou(s)
    tail = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(diffs, [tail, 100 - tail])
    return BootstrapResult(
        diff=a.pooled_iou() - b.pooled_iou(),
        ci_low=float(lo),
        ci_high=float(hi),
        p_not_better=float(np.mean(diffs <= 0)),
    )


def _check_shapes(*arrays: NDArray[np.generic]) -> None:
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"shape mismatch: {sorted(shapes)}")
