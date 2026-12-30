"""Test-split evaluation: U-Net against the threshold baseline, as in notebook 02."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from floodintel.iceye_chips import IceyeChips
from floodintel.inference import predict_chips
from floodintel.metrics import BootstrapResult, ChipCounts, bootstrap_iou_diff, chip_counts, iou
from floodintel.model import ModelCard, WaterNet
from floodintel.sen1floods11 import ChipStack, Split
from floodintel.threshold import ThresholdModel


@dataclass(frozen=True)
class RegionScore:
    region: str
    chips: int
    water_frac: float
    iou_threshold: float
    iou_unet: float


@dataclass(frozen=True)
class Evaluation:
    split: str
    n_chips: int
    threshold_db: float
    cut_off: float
    iou_threshold: float
    iou_unet: float
    diff: float
    diff_ci95: tuple[float, float]
    p_not_better: float
    per_region: list[RegionScore]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate(
    model: WaterNet,
    card: ModelCard,
    threshold: ThresholdModel,
    data: ChipStack,
    split: Split = "test",
    n_resamples: int = 2000,
) -> Evaluation:
    idx = data.indices(split)
    if len(idx) == 0:
        raise ValueError(f"no chips in split {split!r}")
    vv, lab, mask = data.vv[idx], data.label[idx], data.valid[idx]
    pred_unet = predict_chips(model, card.scaling.apply(vv)) > card.cut_off
    pred_thr = threshold.predict(vv)
    boot = bootstrap_iou_diff(
        chip_counts(pred_unet, lab, mask), chip_counts(pred_thr, lab, mask), n_resamples
    )

    regions = np.array([data.chips[i].region for i in idx])
    per_region = []
    for r in sorted(set(regions)):
        s = regions == r
        per_region.append(
            RegionScore(
                region=str(r),
                chips=int(s.sum()),
                water_frac=float((lab[s] == 1).sum() / max(int(mask[s].sum()), 1)),
                iou_threshold=iou(pred_thr[s], lab[s], mask[s]),
                iou_unet=iou(pred_unet[s], lab[s], mask[s]),
            )
        )
    return Evaluation(
        split=split,
        n_chips=len(idx),
        threshold_db=threshold.db,
        cut_off=card.cut_off,
        iou_threshold=iou(pred_thr, lab, mask),
        iou_unet=iou(pred_unet, lab, mask),
        diff=boot.diff,
        diff_ci95=(boot.ci_low, boot.ci_high),
        p_not_better=boot.p_not_better,
        per_region=per_region,
    )


def compare_models(
    challenger: tuple[WaterNet, ModelCard],
    champion: tuple[WaterNet, ModelCard],
    data: ChipStack,
    split: Split = "test",
    n_resamples: int = 2000,
) -> tuple[float, float, BootstrapResult]:
    """IoU of two U-Nets on the same chips, and a paired bootstrap of the difference.

    Each model uses its own input scaling and cut-off from its card.
    """
    idx = data.indices(split)
    if len(idx) == 0:
        raise ValueError(f"no chips in split {split!r}")
    vv, lab, mask = data.vv[idx], data.label[idx], data.valid[idx]

    def masks(m: tuple[WaterNet, ModelCard]) -> np.ndarray:
        model, card = m
        return predict_chips(model, card.scaling.apply(vv)) > card.cut_off

    a, b = masks(challenger), masks(champion)
    boot = bootstrap_iou_diff(chip_counts(a, lab, mask), chip_counts(b, lab, mask), n_resamples)
    return iou(a, lab, mask), iou(b, lab, mask), boot


def compare_models_iceye(
    challenger: tuple[WaterNet, ModelCard],
    champion: tuple[WaterNet, ModelCard],
    scenes: Sequence[IceyeChips],
    n_resamples: int = 2000,
) -> tuple[float, float, BootstrapResult]:
    """IoU for permanent water on ICEYE chips, and a paired bootstrap of the difference.

    Whole scenes are resampled, not chips: chips of one scene share its viewing angle, brightness
    and terrain, so treating them as independent would make the interval far too narrow.
    """
    from floodintel.accuracy import NOT_SCORED
    from floodintel.train_joint import from_iceye

    if len(scenes) < 2:
        raise ValueError("comparing on ICEYE needs chips from at least two scenes")

    def per_scene(m: tuple[WaterNet, ModelCard]) -> ChipCounts:
        model, card = m
        inter, union = [], []
        for scene in scenes:
            s = from_iceye(scene)
            prob = predict_chips(model, card.scaling.apply(s.db + np.float32(s.offset_db)))
            c = chip_counts(
                prob > card.cut_off, s.label, np.isfinite(s.db) & (s.label != NOT_SCORED)
            )
            inter.append(int(c.intersection.sum()))
            union.append(int(c.union.sum()))
        return ChipCounts(np.array(inter, np.int64), np.array(union, np.int64))

    a, b = per_scene(challenger), per_scene(champion)
    return a.pooled_iou(), b.pooled_iou(), bootstrap_iou_diff(a, b, n_resamples)
