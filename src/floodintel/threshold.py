"""The phase 1 baseline: one VV threshold in dB, tuned against labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from floodintel.metrics import iou


@dataclass(frozen=True)
class ThresholdModel:
    """Water where VV σ⁰ (dB) is below `db`. NaN input is never water."""

    db: float

    def predict(self, vv_db: NDArray[np.floating]) -> NDArray[np.bool_]:
        with np.errstate(invalid="ignore"):
            return np.asarray(vv_db < self.db)


def tune_threshold(
    vv_db: NDArray[np.floating],
    truth: NDArray[np.integer],
    mask: NDArray[np.bool_],
    candidates: NDArray[np.floating] | None = None,
) -> tuple[ThresholdModel, NDArray[np.float64]]:
    """Pick the threshold with the highest pooled IoU. Returns the model and the IoU curve.

    The default grid (-25 to -8.25 dB in 0.25 dB steps) is the one used in notebook 01.
    Ties go to the lowest threshold (first maximum).
    """
    grid = np.arange(-25.0, -8.0, 0.25) if candidates is None else np.asarray(candidates)
    curve = np.array([iou(vv_db < t, truth, mask) for t in grid], dtype=np.float64)
    if np.all(np.isnan(curve)):
        raise ValueError("no water in truth or predictions for any candidate threshold")
    return ThresholdModel(float(grid[int(np.nanargmax(curve))])), curve
