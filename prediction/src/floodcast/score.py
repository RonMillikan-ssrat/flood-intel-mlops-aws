"""Scores of the chances, with intervals that resample whole storms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from floodcast.model import CHANCES


def blocks(issued: pd.Series, flood: pd.Series) -> np.ndarray:
    """Weeks, joined wherever a cut would fall within a run of flood days."""
    day = issued.dt.floor("D")
    wet = set(day[flood].unique())
    cuts = pd.date_range(day.min(), day.max() + pd.Timedelta(days=7), freq="7D")
    one = pd.Timedelta(days=1)
    keep = [c for c in cuts if not (c in wet or c - one in wet)]
    return np.searchsorted(pd.DatetimeIndex(keep).to_numpy(), day.to_numpy(), side="right")


def skill(rows: pd.DataFrame, resamples: int = 5000, seed: int = 0) -> dict[str, float]:
    """Brier skill (0: always the average rate, 1: perfect) and the gain over each baseline.

    The interval is of the gain when blocks of `rows.block` are drawn with replacement.
    """
    flood = (rows.y >= 0).to_numpy(float)
    rate = flood.mean()
    scale = len(rows) * rate * (1 - rate)
    out: dict[str, float] = {"flood_days": int(flood.sum()), "rate": rate}
    if not scale:
        return out
    code, n = pd.factorize(rows.block)[0], rows.block.nunique()
    loss = {k: np.bincount(code, (rows[k] - flood) ** 2, n) for k in CHANCES}
    out |= {f"skill_{k}": 1 - v.sum() / scale for k, v in loss.items()}
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples)
    for k in CHANCES[1:]:
        gain = loss[k] - loss["p"]
        low, high = np.quantile(draws @ gain, [0.025, 0.975]) / scale
        out |= {f"gain_{k}": gain.sum() / scale, f"low_{k}": low, f"high_{k}": high}
    return out


def report(rows: pd.DataFrame) -> pd.DataFrame:
    """Skill for all rows, for rivers not yet flooding, and without Boling, by day ahead."""
    rows = rows.assign(block=blocks(rows.issued, rows.y >= 0))
    groups = {
        "all": rows,
        "not yet flooding": rows[rows.x < 0],
        "without Boling": rows[rows.lid != "BOLT2"],
    }
    out = []
    for name, g in groups.items():
        out.append({"rows": name, "day": "1-5", **skill(g)})
        out += [{"rows": name, "day": str(d), **skill(q)} for d, q in g.groupby("day")]
    return pd.DataFrame(out)


def reliability(rows: pd.DataFrame, chance: str = "p") -> pd.DataFrame:
    """What was said against what happened."""
    said = pd.cut(rows[chance], [-1, 0.01, 0.05, 0.1, 0.2, 0.4, 0.7, 1])
    flood = (rows.y >= 0).astype(float)
    table = pd.DataFrame({"said": rows[chance], "happened": flood}).groupby(said, observed=True)
    return table.agg(n=("said", "size"), said=("said", "mean"), happened=("happened", "mean"))


def level_error(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean error of the level in ft: the model, and the level staying as it is."""
    actual = rows.minor + rows.y * rows.scale
    err = pd.DataFrame(
        {
            "model": (rows.level - actual).abs(),
            "same": (rows.minor + rows.x * rows.scale - actual).abs(),
            "day": rows.day,
        }
    )
    high = rows.y > -0.5
    flood = err[high].groupby("day").mean().add_suffix("_high_water")
    return err.groupby("day").mean().join(flood)
