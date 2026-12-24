"""Monitoring of mapped scenes: inputs and predictions against a reference period (phase 9).

There are no labels for ICEYE scenes, so nothing here measures accuracy. What can be watched is
whether new scenes look like the scenes the system was checked on (inputs), whether the model
answers like it did then (predictions), and whether the same scene still gets the same answer
(canaries). Each check works on the per-scene summaries that mapping already writes.

A *profile* is built once from a reference period (e.g. the phase 7 backfill: 41 scenes, 29
mapped). A *check* compares a window of new summaries (a day, a run) with it:

| check | on | flags |
|---|---|---|
| range | each scene, each feature | a value outside the reference by more than `RANGE_TOL` |
| shift | the window, each feature | another distribution: KS statistic, permutation p-value |
| gate rate | the window | more gate rejections than the reference rate makes plausible |
| processor | each scene | an ICEYE processor version not in the reference |
| canary | scenes also in the reference | another answer from the same model, tile and padding |
| model | the window | maps by another model version; its change on reference scenes (info) |

Severity: "alert" for window-level evidence and canaries (unlikely by chance), "warn" for single
out-of-range values (expected now and then with a 29-scene reference).
"""

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

# feature -> how to read it from a summary; inputs are known for every scene (the gate runs
# first), predictions only for mapped ones
INPUT_FEATURES = {
    "calibrated_median_sigma0_db": ("calibration", "median_sigma0_db"),
    "dn_p1_over_median": ("calibration", "dn_p1_over_median"),
}
PREDICTION_FEATURES = {
    "water_frac_unet": ("water_frac_unet",),
    "water_frac_threshold": ("water_frac_threshold",),
    "agreement_iou": ("agreement_iou",),
}
FEATURES = {**INPUT_FEATURES, **PREDICTION_FEATURES}

SHIFT_P = 0.01  # window-level alerts: p-value below this
GATE_P = 0.01
# A canary (a reference scene mapped again with the same model, tile and padding) must give
# the same answer: measured, a re-run on another machine matched the U-Net water fraction to
# all digits and the median sigma0 to 1e-6 dB. The tolerances leave room for other CPUs and
# library versions, not for a change in calibration or inference.
CANARY_TOL = {"water_frac_unet": 1e-4, "median_sigma0_db": 0.01}
# The range check needs the same room: the reference scene that holds a feature's extreme, mapped
# again, can land just past it (measured on AWS: U-Net water fraction of 67Z6P0 5e-8 above the
# maximum, which is its own value on Google Cloud). As for canaries, float noise only.
RANGE_TOL = {
    "calibrated_median_sigma0_db": 0.01,
    "dn_p1_over_median": 1e-4,
    "water_frac_unet": 1e-4,
    "water_frac_threshold": 1e-4,
    "agreement_iou": 1e-4,
}
# Fewer scenes than this: no shift check. Measured on the 29 gate-passed backfill scenes
# (docs/phases/09-monitoring.md): 10 scenes catch a +3 dB calibration offset 43% of the time,
# 20 scenes 72%, 40 scenes 94%; a doubled water fraction hardly ever. Below 20 the check would
# mostly raise its ~1% per-feature false alarms. At 1-2 open-data scenes a month, it is for
# reviews over long periods; per-scene checks do the day-to-day work.
MIN_WINDOW_FOR_SHIFT = 20
PERMUTATIONS = 5000


def _get(summary: dict[str, Any], path: tuple[str, ...]) -> float | None:
    v: Any = summary
    for k in path:
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return float(v) if isinstance(v, int | float) else None


def scene_id(summary: dict[str, Any]) -> str:
    return str(summary.get("calibration", {}).get("scene_id", ""))


def features(summary: dict[str, Any]) -> dict[str, float]:
    """The monitored numbers of one summary: none for a scene the gate rejected (the gate rate
    check counts those; their numbers would swamp the others'), predictions only if mapped."""
    if not summary.get("calibration", {}).get("passed"):
        return {}
    names = FEATURES if summary.get("mapped") else INPUT_FEATURES
    out = {}
    for name, path in names.items():
        if (v := _get(summary, path)) is not None:
            out[name] = v
    return out


@dataclass
class Profile:
    name: str
    created: str
    model_resolved: str | None
    scenes: int
    mapped: int
    gate_pass_rate: float
    processors: list[str]
    values: dict[str, list[float]]  # feature -> reference values, sorted
    canaries: dict[str, dict[str, Any]] = field(default_factory=dict)  # scene -> answer

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Profile":
        return cls(**d)


def build_profile(summaries: Sequence[dict[str, Any]], name: str) -> Profile:
    if not summaries:
        raise ValueError("no summaries to build a profile from")
    models = {s["model_resolved"] for s in summaries if s.get("mapped") and s.get("model_resolved")}
    if len(models) > 1:
        raise ValueError(f"reference maps come from several models: {sorted(models)}")
    values: dict[str, list[float]] = {f: [] for f in FEATURES}
    canaries = {}
    for s in summaries:
        for k, v in features(s).items():
            values[k].append(v)
        if s.get("mapped"):
            canaries[scene_id(s)] = {
                "setup": [s.get("tile"), s.get("pad")],
                **{k: s[k] for k in CANARY_TOL if k in s},
            }
    passed = sum(bool(s.get("calibration", {}).get("passed")) for s in summaries)
    return Profile(
        name=name,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        model_resolved=models.pop() if models else None,
        scenes=len(summaries),
        mapped=sum(bool(s.get("mapped")) for s in summaries),
        gate_pass_rate=passed / len(summaries),
        processors=sorted({str(s.get("calibration", {}).get("processor")) for s in summaries}),
        values={k: sorted(v) for k, v in values.items()},
        canaries=canaries,
    )


def ks_statistic(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Largest gap between the two empirical CDFs."""
    xa, xb = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.concatenate([xa, xb])
    cdf_a = np.searchsorted(xa, grid, side="right") / len(xa)
    cdf_b = np.searchsorted(xb, grid, side="right") / len(xb)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_permutation_p(
    window: Sequence[float], reference: Sequence[float], n: int = PERMUTATIONS, seed: int = 0
) -> tuple[float, float]:
    """KS statistic and its permutation p-value: how often a random split of the pooled values
    is at least as far apart. Exact enough for small samples, no distribution assumed."""
    d = ks_statistic(window, reference)
    pooled = np.asarray([*window, *reference], float)
    rng = np.random.default_rng(seed)
    k = len(window)
    hits = 0
    for _ in range(n):
        perm = rng.permutation(pooled)
        if ks_statistic(perm[:k], perm[k:]) >= d - 1e-12:
            hits += 1
    return d, (hits + 1) / (n + 1)


def binomial_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return float(sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


@dataclass
class Finding:
    check: str
    severity: str  # "alert" | "warn" | "info"
    message: str
    scene: str | None = None
    feature: str | None = None
    value: float | None = None


@dataclass
class Report:
    profile: str
    checked: str
    scenes: int
    mapped: int
    models: list[str]
    findings: list[Finding]

    @property
    def alerts(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "alert"]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["counts"] = {
            s: sum(f.severity == s for f in self.findings) for s in ("alert", "warn", "info")
        }
        return d


def check(window: Sequence[dict[str, Any]], profile: Profile) -> Report:
    findings: list[Finding] = []
    win_values: dict[str, list[float]] = {f: [] for f in FEATURES}
    new_model_changes: list[float] = []  # canary scenes mapped by another model: now - then
    for s in window:
        sid = scene_id(s)
        for name, v in features(s).items():
            win_values[name].append(v)
            ref = profile.values.get(name) or []
            tol = RANGE_TOL[name]
            if ref and not ref[0] - tol <= v <= ref[-1] + tol:
                findings.append(
                    Finding(
                        "range", "warn",
                        f"{name} {v:.4g} outside the reference range [{ref[0]:.4g}, {ref[-1]:.4g}]",
                        sid, name, v,
                    )
                )  # fmt: skip
        proc = str(s.get("calibration", {}).get("processor"))
        if proc not in profile.processors:
            findings.append(
                Finding("processor", "warn", f"processor {proc} not in the reference", sid)
            )
        canary = profile.canaries.get(sid)
        same_setup = [s.get("tile"), s.get("pad")] == (canary or {}).get("setup")
        if canary and s.get("mapped") and same_setup:
            if s.get("model_resolved") != profile.model_resolved:
                new_model_changes.append(s["water_frac_unet"] - canary["water_frac_unet"])
            else:
                for k, tol in CANARY_TOL.items():
                    then, now = canary.get(k), s.get(k)
                    if then is not None and now is not None and abs(now - then) > tol:
                        findings.append(
                            Finding(
                                "canary", "alert",
                                f"same scene, model, tile and padding: {k} {now:.6g}, "
                                f"reference {then:.6g} (tolerance {tol:g})",
                                sid, k, now,
                            )
                        )  # fmt: skip

    for name, vals in win_values.items():
        ref = profile.values.get(name) or []
        if len(vals) >= MIN_WINDOW_FOR_SHIFT and len(ref) >= 5:
            d, p = ks_permutation_p(vals, ref)
            if p < SHIFT_P:
                findings.append(
                    Finding(
                        "shift", "alert",
                        f"{name}: {len(vals)} scenes differ from the reference "
                        f"(KS {d:.2f}, permutation p {p:.4f})",
                        feature=name, value=p,
                    )
                )  # fmt: skip

    n = len(window)
    rejected = sum(not s.get("calibration", {}).get("passed") for s in window)
    if n and rejected:
        p = binomial_tail(rejected, n, 1 - profile.gate_pass_rate)
        if p < GATE_P:
            findings.append(
                Finding(
                    "gate_rate", "alert",
                    f"{rejected} of {n} scenes rejected by the gate; the reference rate "
                    f"{1 - profile.gate_pass_rate:.0%} makes that unlikely (p {p:.4f})",
                    value=p,
                )
            )  # fmt: skip

    models = sorted({str(s["model_resolved"]) for s in window if s.get("model_resolved")})
    other = [m for m in models if m != profile.model_resolved]
    if other:
        findings.append(
            Finding(
                "model", "info",
                f"maps made by {', '.join(other)}; the reference is {profile.model_resolved}",
            )
        )  # fmt: skip
    if new_model_changes:
        med = float(np.median(new_model_changes))
        findings.append(
            Finding(
                "model", "info",
                f"on {len(new_model_changes)} reference scenes the new model's U-Net water "
                f"fraction changed by {med:+.2%} (median, percentage points)",
                feature="water_frac_unet", value=med,
            )
        )  # fmt: skip
    return Report(
        profile=profile.name,
        checked=datetime.now(UTC).isoformat(timespec="seconds"),
        scenes=n,
        mapped=sum(bool(s.get("mapped")) for s in window),
        models=models,
        findings=findings,
    )


def summary_paths(locations: Iterable[str]) -> list[str]:
    """Files as given; directories and s3:// prefixes: the map summaries (water_*.json) in them."""
    from pathlib import Path

    from floodintel import storage

    out: list[str] = []
    for loc in locations:
        if (storage.is_remote(loc) and not loc.endswith(".json")) or Path(loc).is_dir():
            out += [
                p for p in storage.find(loc, ".json") if p.rsplit("/", 1)[-1].startswith("water_")
            ]
        else:
            out.append(loc)
    return out


def load_summaries(paths: Iterable[str]) -> list[dict[str, Any]]:
    """Map summaries from files that are either a summary, a cloud run report (`rows`, each a
    summary) or an Airflow run report (`scenes`, each with the path of its `summary`). Other
    JSON files (profiles, monitoring reports) are skipped."""
    from floodintel import storage

    out: list[dict[str, Any]] = []
    for p in paths:
        d = json.loads(storage.read_text(p))
        if not isinstance(d, dict):
            continue
        if "calibration" in d:
            out.append(d)
        elif isinstance(d.get("rows"), list):
            out += [r for r in d["rows"] if isinstance(r, dict) and "calibration" in r]
        elif isinstance(d.get("scenes"), list):
            refs = [r["summary"] for r in d["scenes"] if isinstance(r, dict) and r.get("summary")]
            out += load_summaries(refs)
    return out


def message(report: Report) -> str:
    """One text block for a chat webhook (Slack's and most others' {"text": ...})."""
    c = report.to_dict()["counts"]
    head = (
        f"floodintel monitoring: {c['alert']} alert(s), {c['warn']} warning(s) for "
        f"{report.scenes} scene(s) against {report.profile}"
    )
    lines = [f"- [{f.severity}] {f.check}{f' {f.scene}' if f.scene else ''}: {f.message}"
             for f in report.findings if f.severity != "info"]  # fmt: skip
    return "\n".join([head, *lines[:20]])
