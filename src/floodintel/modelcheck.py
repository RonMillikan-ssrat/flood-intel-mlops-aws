"""Model smoke test: checks a checkpoint must pass before it is used, with no dataset needed.

Accuracy is measured by `evaluate` on Sen1Floods11. These checks cover what can go wrong
*around* accuracy, cheaply enough for CI and for every promotion:

- contract, `shape`: output has the input's shape, for a shape not a multiple of 16
  (padding and cropping bugs);
- contract, `nan_in_nan_out` and `probability_range`: NaN input pixels give NaN, all others a
  probability in [0, 1] (no-data handling, a missing sigmoid);
- contract, `deterministic`: two runs are bitwise equal (dropout or batch norm left in
  training mode);
- contract, `card`: cut-off in (0, 1) and a plausible dB scaling range (a corrupted card);
- behaviour, `dark_is_water` and `bright_is_land`: speckled open water (-25 dB) is mapped as
  water and land (-10 dB) as not (inverted labels or scaling, an untrained model);
- tiling, `tile_seam_flips`: mask pixels that change between tiled and untiled inference,
  reported only.

The behaviour scenes are 4-look speckle (gamma-distributed intensity) around a constant mean.
-25 dB and -10 dB lie far either side of the tuned threshold (-16.75 dB), so a trained model
should be near 100% and 0%. Measured: the two phase 3 models map >= 99.99% of the dark scene
and 0% of the bright one as water; a 1-epoch model trained on 4 chips maps 100% and 94.6% (it
calls almost everything water) and fails.

Tiling is reported, not gated: it depends on the `pad` in use as much as on the model. The
U-Net's receptive field is +-94 px; `pad` 32 holds 99.9% of the input-gradient weight, and the
phase 3 models change 0.02% and 0.4% of mask pixels with 128-px tiles on a scene of many
water/land edges.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import NDArray

from floodintel.inference import water_probability
from floodintel.model import ModelCard, WaterNet

# vv_db, tile, pad -> probability
ProbFn = Callable[[NDArray[np.float32], int, int], NDArray[np.float32]]

DARK_DB, BRIGHT_DB = -25.0, -10.0
MIN_DARK_WATER, MAX_BRIGHT_WATER = 0.95, 0.05


@dataclass(frozen=True)
class Check:
    name: str
    kind: str  # contract | behaviour | tiling
    passed: bool
    value: float | str
    limit: str
    gating: bool = True


@dataclass(frozen=True)
class ModelCheckReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.gating)

    @property
    def failed(self) -> list[str]:
        return [c.name for c in self.checks if c.gating and not c.passed]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "failed": self.failed,
            "checks": [asdict(c) for c in self.checks],
        }


def speckle_scene(
    mean_db: NDArray[np.floating] | float, shape: tuple[int, int], looks: int = 4, seed: int = 0
) -> NDArray[np.float32]:
    """dB image of `looks`-look speckle (mean-1 gamma intensity) around `mean_db`."""
    rng = np.random.default_rng(seed)
    intensity = 10 ** (np.broadcast_to(mean_db, shape) / 10) * rng.gamma(looks, 1 / looks, shape)
    return np.asarray(10 * np.log10(intensity), dtype=np.float32)


def patchwork_scene(shape: tuple[int, int], block: int = 50, seed: int = 0) -> NDArray[np.float32]:
    """Blocks of open water (-22 dB) and land (-8 dB): many edges, for the tiling check."""
    rng = np.random.default_rng(seed)
    nb = (-(-shape[0] // block), -(-shape[1] // block))
    mean = np.kron(rng.choice([-22.0, -8.0], nb), np.ones((block, block)))[: shape[0], : shape[1]]
    return speckle_scene(mean, shape, seed=seed + 1)


def run_checks(
    prob: ProbFn,
    card: ModelCard,
    tile: int = 1024,
    pad: int = 32,
    behaviour: bool = True,
) -> ModelCheckReport:
    """All checks for a probability function and its card (see the module docstring)."""
    checks: list[Check] = []

    sc = card.scaling
    checks.append(
        Check(
            "card",
            "contract",
            0.0 < card.cut_off < 1.0 and -60.0 <= sc.lo < sc.hi <= 30.0,
            f"cut_off {card.cut_off}, scaling [{sc.lo:.2f}, {sc.hi:.2f}] dB",
            "0 < cut_off < 1, -60 <= lo < hi <= 30 dB",
        )
    )

    x = speckle_scene(-15.0, (301, 413))  # neither dimension a multiple of 16
    x[100:140, 100:180] = np.nan
    x[0, :] = np.nan  # a no-data border row
    a = prob(x, tile, pad)
    checks.append(Check("shape", "contract", a.shape == x.shape, str(a.shape), str(x.shape)))
    if a.shape == x.shape:
        nan_in = ~np.isfinite(x)
        nan_ok = bool(np.isnan(a[nan_in]).all())
        v = a[~nan_in]
        in_range = bool(np.isfinite(v).all() and v.min() >= 0.0 and v.max() <= 1.0)
        checks.append(Check("nan_in_nan_out", "contract", nan_ok, str(nan_ok), "True"))
        checks.append(
            Check(
                "probability_range",
                "contract",
                in_range,
                f"[{np.nanmin(v):.4g}, {np.nanmax(v):.4g}]" if v.size else "empty",
                "finite, within [0, 1]",
            )
        )
        b = prob(x, tile, pad)
        same = bool(np.array_equal(a, b, equal_nan=True))
        checks.append(Check("deterministic", "contract", same, str(same), "bitwise equal"))

    if behaviour:
        for name, db in (("dark_is_water", DARK_DB), ("bright_is_land", BRIGHT_DB)):
            p = prob(speckle_scene(db, (256, 256), seed=2), tile, pad)
            frac = float((p > card.cut_off).mean())
            dark = db == DARK_DB
            ok = frac >= MIN_DARK_WATER if dark else frac <= MAX_BRIGHT_WATER
            limit = f">= {MIN_DARK_WATER}" if dark else f"<= {MAX_BRIGHT_WATER}"
            checks.append(
                Check(name, "behaviour", ok, round(frac, 4), f"{limit} water at {db:g} dB")
            )

    # tiled with small tiles (many seams) vs one tile holding the whole scene
    y = patchwork_scene((512, 512))
    whole = prob(y, 1024, pad) > card.cut_off
    small = min(tile, 128)
    tiled = prob(y, small, pad) > card.cut_off
    flips = float((whole != tiled).mean())
    checks.append(
        Check(
            "tile_seam_flips",
            "tiling",
            True,
            flips,
            f"reported only: mask pixels changed with {small}-px tiles, pad {pad}",
            gating=False,
        )
    )
    return ModelCheckReport(checks)


def check_model(
    model: WaterNet, card: ModelCard, tile: int = 1024, pad: int = 32, behaviour: bool = True
) -> ModelCheckReport:
    """`run_checks` for a U-Net, through the same `water_probability` the ICEYE map uses."""

    def prob(vv: NDArray[np.float32], t: int, p: int) -> NDArray[np.float32]:
        return water_probability(model, card.scaling, vv, tile=t, pad=p)

    return run_checks(prob, card, tile=tile, pad=pad, behaviour=behaviour)
