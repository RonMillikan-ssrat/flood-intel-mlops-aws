"""The locked recipe (ADR 0018), and the two baselines it has to beat.

Levels are compared across gauges as x = (level - flood stage) / (flood stage - usual level): -1 is
a usual day, 0 is flood stage. River flow becomes a level through one curve per gauge.

The chance of flooding is the mean of two simple models:
- boosted trees that predict the change of level, turned into a chance by logistic regression;
- logistic regression on the same inputs, per day ahead.
Baselines, each turned into a chance the same way for every gauge. Of the conversions tried on the
training years, each has the one that made it strongest:
- `p_same`: from today's level alone;
- `p_noaa`: from the National Water Model's flow alone.

Whatever turns a prediction into a chance is fitted on years its predictor has not seen, inside
`fit`. So scoring a held-out year with `cross_validate` uses nothing of that year at any step.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from floodcast.data import DAYS

MIN_DAYS = 200  # of level and flow together, to fit a gauge's curve
LINEAR = ["x", "d6", "d24", "d72", "hi72", "noaa", "noaa_max", "noaa_min", "rise", "before", "gap"]
TREES = ["day", "scale", *LINEAR, "sin", "cos"]
CHANCES = ["p", "p_same", "p_noaa"]


@dataclass
class Rating:
    """Level from flow at one gauge: rising throughout, a straight line above the highest 2%."""

    curve: IsotonicRegression
    high: float
    x0: float
    y0: float
    slope: float

    @classmethod
    def fit(cls, flow: np.ndarray, level: np.ndarray) -> Rating:
        x = np.log1p(flow)
        curve = IsotonicRegression(out_of_bounds="clip").fit(x, level)
        high = float(np.quantile(x, 0.98))
        top = x >= high
        steep = top.sum() > 10 and np.ptp(x[top]) > 0.1
        slope = max(float(np.polyfit(x[top], level[top], 1)[0]), 0.0) if steep else 0.0
        return cls(curve, high, float(np.median(x[top])), float(np.median(level[top])), slope)

    def __call__(self, flow: np.ndarray) -> np.ndarray:
        x = np.log1p(np.asarray(flow, float))
        line = self.y0 + self.slope * (x - self.x0)
        floor = self.curve.predict([self.high])[0]
        return np.where(x < self.high, self.curve.predict(x), np.maximum(line, floor))


@dataclass
class Inputs:
    """What turns the table of `data.build` into model inputs, learned from training rows."""

    ratings: dict[str, Rating] = field(default_factory=dict)
    usual: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, table: pd.DataFrame) -> Inputs:
        out = cls()
        for lid, g in table.dropna(subset=["y1"]).groupby("lid"):
            usual = float(g.now.median())
            if len(g) >= MIN_DAYS and usual < g.minor.iloc[0]:
                out.ratings[str(lid)] = Rating.fit(g.mean1.to_numpy(), g.y1.to_numpy())
                out.usual[str(lid)] = usual
        return out

    def __call__(self, table: pd.DataFrame) -> pd.DataFrame:
        """One row per gauge, issue time and day ahead. Gauges without a curve are left out."""
        parts = []
        year = 2 * np.pi * pd.DatetimeIndex(table.issued).day_of_year.to_numpy() / 365
        table = table.assign(sin=np.sin(year), cos=np.cos(year))
        for lid, g in table.groupby("lid"):
            rating = self.ratings.get(str(lid))
            if rating is None:
                continue
            scale = g.minor - self.usual[str(lid)]
            today = rating(g.flow0.to_numpy())
            noaa = {
                (how, d): (rating(g[f"{how}{d}"].to_numpy()) - g.minor) / scale
                for how in ("mean", "max", "min")
                for d in DAYS
            }
            for d in DAYS:
                parts.append(
                    pd.DataFrame(
                        {
                            "lid": lid,
                            "issued": g.issued,
                            "day": d,
                            "minor": g.minor,
                            "scale": scale,
                            "x": (g.now - g.minor) / scale,
                            "d6": (g.now - g.was6) / scale,
                            "d24": (g.now - g.was24) / scale,
                            "d72": (g.now - g.was72) / scale,
                            "hi72": (g.hi72 - g.minor) / scale,
                            "noaa": noaa["mean", d],
                            "noaa_max": noaa["max", d],
                            "noaa_min": noaa["min", d],
                            "rise": noaa["mean", d] - (today - g.minor) / scale,
                            "before": noaa["mean", max(d - 1, 1)],
                            "gap": (g.now - today) / scale,
                            "sin": g.sin,
                            "cos": g.cos,
                            "y": (g[f"y{d}"] - g.minor) / scale if f"y{d}" in g else np.nan,
                        }
                    )
                )
        return pd.concat(parts, ignore_index=True)


def linear_inputs(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Plus what a straight line cannot say: a river above flood stage now is flooding."""
    z = rows[columns].fillna(0).clip(-3, 3)
    return z.assign(above=(rows.x >= 0).astype(float), over=rows.x.clip(0, 3))


def folds(issued: pd.Series) -> pd.Series:
    """The year held out together. The last months of 2018 go with 2019."""
    return issued.dt.year.clip(lower=2019)


@dataclass
class Model:
    inputs: Inputs
    change: LGBMRegressor  # weighted towards high water; feeds the chance
    level: LGBMRegressor  # unweighted; the level that is shown
    linear: dict[int, Pipeline]
    trees_chance: dict[int, LogisticRegression]
    same: dict[int, LogisticRegression]
    noaa: dict[int, LogisticRegression]

    @classmethod
    def fit(cls, table: pd.DataFrame) -> Model:
        fold = folds(table.issued)
        if fold.nunique() < 2:
            raise ValueError("fitting needs at least two years")
        unseen = pd.concat(
            [_predict_held_out(table[fold != f], table[fold == f]) for f in sorted(fold.unique())],
            ignore_index=True,
        )
        inputs = Inputs.fit(table)
        rows = inputs(table).dropna(subset=["y"])
        linear, chance, same, noaa = {}, {}, {}, {}
        for d in DAYS:
            now, out = rows[rows.day == d], unseen[unseen.day == d]
            linear[d] = _linear().fit(linear_inputs(now, LINEAR), now.y >= 0)
            chance[d] = LogisticRegression().fit(linear_inputs(out, ["change", "x"]), out.y >= 0)
            same[d] = LogisticRegression().fit(linear_inputs(now, ["x"]), now.y >= 0)
            noaa[d] = LogisticRegression().fit(out[["noaa"]].clip(-3, 3), out.y >= 0)
        return cls(inputs, _trees(rows, True), _trees(rows, False), linear, chance, same, noaa)

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """Chances per gauge, issue time and day ahead, and the level in ft."""
        rows = self.inputs(table)
        rows["change"] = rows.x + self.change.predict(rows[TREES])
        rows["level"] = rows.minor + rows.scale * (rows.x + self.level.predict(rows[TREES]))
        for d in DAYS:
            i = rows.day == d
            q = rows[i]
            a = self.trees_chance[d].predict_proba(linear_inputs(q, ["change", "x"]))[:, 1]
            b = self.linear[d].predict_proba(linear_inputs(q, LINEAR))[:, 1]
            rows.loc[i, "p"] = (a + b) / 2
            rows.loc[i, "p_same"] = self.same[d].predict_proba(linear_inputs(q, ["x"]))[:, 1]
            rows.loc[i, "p_noaa"] = self.noaa[d].predict_proba(q[["noaa"]].clip(-3, 3))[:, 1]
        return rows


def _linear() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000))


def _trees(rows: pd.DataFrame, high_water: bool) -> LGBMRegressor:
    trees = LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=200,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=10,
        random_state=0,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    weight = 1 + 20 * (rows.y > -0.5) if high_water else None
    return trees.fit(rows[TREES], rows.y - rows.x, sample_weight=weight)


def _predict_held_out(train: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    inputs = Inputs.fit(train)
    trees = _trees(inputs(train).dropna(subset=["y"]), True)
    rows = inputs(held).dropna(subset=["y"])
    return rows.assign(change=rows.x + trees.predict(rows[TREES]))


def cross_validate(table: pd.DataFrame) -> Iterator[pd.DataFrame]:
    """Each year predicted by a model fitted on the others."""
    fold = folds(table.issued)
    for f in sorted(fold.unique()):
        yield Model.fit(table[fold != f]).predict(table[fold == f]).dropna(subset=["y"])
