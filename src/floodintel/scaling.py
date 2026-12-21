"""The model's input contract: how VV backscatter in dB becomes network input.

The same scaling must be applied at training and at inference, on any sensor. It is a small
frozen object saved inside every checkpoint, so a model can never be run with a different one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class DbScaling:
    """Clip VV dB to [lo, hi] and map linearly to [0, 1]; NaN (no data) maps to 0."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.lo) or not np.isfinite(self.hi) or self.hi <= self.lo:
            raise ValueError(f"need finite lo < hi, got lo={self.lo}, hi={self.hi}")

    @classmethod
    def from_percentiles(cls, db: FloatArray, low: float = 0.5, high: float = 99.5) -> DbScaling:
        """Fit the clip range to percentiles of the finite training pixels."""
        v = db[np.isfinite(db)]
        if v.size == 0:
            raise ValueError("no finite values to fit the scaling on")
        lo, hi = np.percentile(v, [low, high])
        return cls(float(lo), float(hi))

    def apply(self, db: FloatArray) -> NDArray[np.float32]:
        y = (np.clip(db, self.lo, self.hi) - self.lo) / (self.hi - self.lo)
        return np.nan_to_num(y, nan=0.0).astype(np.float32)
