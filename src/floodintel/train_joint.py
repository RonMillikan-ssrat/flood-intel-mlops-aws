"""Training `resunet.ResUNet` on Sen1Floods11 and ICEYE chips together (ADR 0013).

Two kinds of labels meet here: Sen1Floods11's hand-drawn water, floods included, on Sentinel-1;
and public maps of permanent water on ICEYE scenes. The first teaches what flood water looks
like, the second what ICEYE looks like. A pixel without a label takes no part in the loss.

Nothing is chosen on the test splits. The cut-off is chosen on the valid splits of both data
sets; the weights kept are the running average at the end of training, not the best epoch: with
four validation scenes, the best epoch would mostly be the luckiest one.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from floodintel.accuracy import NOT_SCORED, add, count, scores
from floodintel.config import IceyeConfig, JointTrainConfig
from floodintel.iceye_chips import IceyeChips
from floodintel.inference import predict_chips
from floodintel.model import ModelCard, WaterNet, save_checkpoint
from floodintel.resunet import ResUNet, download_weights
from floodintel.scaling import DbScaling
from floodintel.sen1floods11 import ChipStack
from floodintel.train import CUT_GRID, masked_bce_dice

log = logging.getLogger(__name__)

# 12 m pixels, near enough for all chips: it only decides which scenes have too little water
# (or land) for a score
_PIXEL_KM2 = 1.44e-4
NORM_BATCHES = 50  # training batches the batch-norm statistics are measured on


@dataclass(frozen=True)
class LabelledChips:
    """One source of training chips: Sen1Floods11, or one ICEYE scene."""

    name: str
    db: NDArray[np.float32]
    label: NDArray[np.uint8]  # 1 water, 0 land, 255 no label
    iceye: bool
    offset_db: float = 0.0  # added before the random brightness


@dataclass
class JointResult:
    card: ModelCard
    history: list[dict[str, float]] = field(default_factory=list)
    cut_sweep: dict[float, dict[str, float]] = field(default_factory=dict)
    valid: dict[str, Any] = field(default_factory=dict)
    minutes: float = 0.0


def from_sen1floods11(data: ChipStack, split: str) -> LabelledChips:
    idx = np.flatnonzero([c.split == split for c in data.chips])
    label = np.where(data.valid[idx], data.label[idx].astype(np.int16), NOT_SCORED)
    return LabelledChips("sen1floods11", data.vv[idx], label.astype(np.uint8), iceye=False)


def from_iceye(chips: IceyeChips, cfg: IceyeConfig | None = None) -> LabelledChips:
    """A scene far too bright for the mapping pipeline (it would be refused there) is moved to
    the middle of the accepted range; within the range, brightness is left as it is."""
    lo, hi = (cfg or IceyeConfig()).sigma0_median_db_range
    median = float(np.nanmedian(chips.db[:, ::8, ::8]))
    offset = 0.0 if lo < median < hi else (lo + hi) / 2 + 2.5 - median
    return LabelledChips(chips.scene, chips.db, chips.label, iceye=True, offset_db=offset)


def augment(
    db: NDArray[np.float32], label: NDArray[np.uint8], source: LabelledChips,
    cfg: JointTrainConfig, rng: np.random.Generator,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:  # fmt: skip
    """Random brightness (ICEYE only), rotation by k*90 degrees and horizontal flip."""
    if source.iceye:
        trend = np.linspace(-1, 1, db.shape[0], dtype=np.float32)[:, None]
        shift = source.offset_db + rng.normal(0, cfg.offset_db)
        db = (db + shift + trend * rng.normal(0, cfg.trend_db)).astype(np.float32)
    k = int(rng.integers(4))
    db, label = np.rot90(db, k), np.rot90(label, k)
    if rng.integers(2):
        db, label = db[:, ::-1], label[:, ::-1]
    return db, label


def measure_norms(
    model: torch.nn.Module,
    batches: Iterable[NDArray[np.float32]],
    bfloat16: bool = False,
) -> None:
    """Set the batch-norm statistics to their mean over `batches` (scaled chips, (N, H, W))."""
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    model.eval()
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # a plain mean over the batches
        norm.train()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bfloat16):
        for x in batches:
            model(torch.from_numpy(x[:, None]))
    model.eval()


def counts_by_source(
    model: WaterNet, card: ModelCard, sources: Sequence[LabelledChips], cut_offs: Sequence[float]
) -> dict[str, list[dict[str, float]]]:
    """For each source, its areas (accuracy.COUNTS, km2) at each cut-off."""
    out: dict[str, list[dict[str, float]]] = {}
    for s in sources:
        prob = predict_chips(model, card.scaling.apply(s.db + np.float32(s.offset_db)))
        valid = np.isfinite(s.db)
        out[s.name] = [add([count(prob > c, valid, s.label)], _PIXEL_KM2) for c in cut_offs]
    return out


def score_sources(
    counts: Mapping[str, list[dict[str, float]]], at: int = 0
) -> dict[str, dict[str, float | None]]:
    """Scores of each source and of all ICEYE scenes pooled ("iceye")."""
    out = {name: scores(c[at]) for name, c in counts.items()}
    out["iceye"] = scores(add(c[at] for name, c in counts.items() if name != "sen1floods11"))
    return out


def train_joint(
    cfg: JointTrainConfig,
    sen1floods11: ChipStack,
    iceye: Sequence[IceyeChips],
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> JointResult:
    """Train on the train splits, choose the cut-off on the valid splits, save a checkpoint."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    train = [from_sen1floods11(sen1floods11, "train")]
    train += [from_iceye(c) for c in iceye if c.split == "train"]
    valid = [from_sen1floods11(sen1floods11, "valid")]
    valid += [from_iceye(c) for c in iceye if c.split == "valid"]
    if len(train) < 2 or len(valid) < 2 or not len(train[0].db) or not len(valid[0].db):
        raise ValueError("need train and valid chips of both data sets")

    index = np.array(
        [
            (i, j)
            for i, s in enumerate(train)
            for j in range(len(s.db))
            for _ in range(1 if s.iceye else cfg.sen1floods11_repeat)
        ]
    )
    scaling = DbScaling(*cfg.clip_db)
    model = ResUNet(scaling.hi - scaling.lo)
    model.load_imagenet(download_weights(cfg.weights_path))
    average = copy.deepcopy(model).requires_grad_(False)
    steps = len(index) // cfg.batch
    if steps == 0:
        raise ValueError(f"{len(index)} training chips do not fill a batch of {cfg.batch}")
    opt = torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": cfg.lr_pretrained},
            {"params": list(model.new_parameters()), "lr": cfg.lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[cfg.lr_pretrained, cfg.lr],
        pct_start=cfg.warm_up,
        total_steps=cfg.epochs * steps,
    )
    card = ModelCard(0, 0, scaling, 0.5, cfg.epochs - 1, arch="resunet18")
    result = JointResult(card)

    def sample() -> Iterator[NDArray[np.float32]]:
        """The same mixed training batches every time, without random brightness."""
        pick = np.random.default_rng(1)
        for _ in range(NORM_BATCHES):
            chosen = index[pick.choice(len(index), cfg.batch, replace=False)]
            chips = [train[i].db[j] + np.float32(train[i].offset_db) for i, j in chosen]
            yield scaling.apply(np.stack(chips))

    t0, step = time.time(), 0
    for epoch in range(cfg.epochs):
        model.train()
        order, losses = rng.permutation(len(index)), []
        for k in range(steps):
            xs, ys = [], []
            for i, j in index[order[k * cfg.batch : (k + 1) * cfg.batch]]:
                s = train[i]
                db, label = augment(s.db[j], s.label[j], s, cfg, rng)
                xs.append(scaling.apply(db))
                ys.append(label)
            x = torch.from_numpy(np.stack(xs)[:, None])
            y = torch.from_numpy(np.stack(ys)[:, None])
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.bfloat16):
                logits = model(x)
            loss = masked_bce_dice(logits.float(), (y == 1).float(), (y != NOT_SCORED).float())
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            step += 1
            # a plain mean over the first steps, then exponential
            weight = max(cfg.average, 1 / (step + 1))
            for a, p in zip(average.parameters(), model.parameters(), strict=True):
                a.lerp_(p.detach(), weight)
        measure_norms(average, sample(), cfg.bfloat16)
        now = score_sources(counts_by_source(average, card, valid, [0.5]))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "valid_iou": now["sen1floods11"]["iou"] or 0.0,
            "valid_iceye_recall": now["iceye"]["recall"] or 0.0,
            "valid_iceye_false_water_rate": now["iceye"]["false_water_rate"] or 0.0,
            "valid_iceye_iou": now["iceye"]["iou"] or 0.0,
        }
        result.history.append(row)
        log.info("epoch %d: %s", epoch, {k: round(v, 4) for k, v in row.items()})
        if on_epoch:
            on_epoch(row)

    cuts = [float(c) for c in CUT_GRID]
    counts = counts_by_source(average, card, valid, cuts)
    for n, cut in enumerate(cuts):
        at = score_sources(counts, n)
        result.cut_sweep[cut] = {
            "sen1floods11": at["sen1floods11"]["iou"] or 0.0,
            "iceye": at["iceye"]["iou"] or 0.0,
        }
    best = max(cuts, key=lambda c: sum(result.cut_sweep[c].values()))
    result.valid = score_sources(counts, cuts.index(best))
    result.card = ModelCard(0, 0, scaling, best, cfg.epochs - 1, arch="resunet18")
    result.minutes = (time.time() - t0) / 60
    save_checkpoint(cfg.model_path, average, result.card)
    return result


def evaluate_iceye(
    model: WaterNet, card: ModelCard, iceye: Sequence[IceyeChips]
) -> dict[str, dict[str, float | None]]:
    """A model's scores on ICEYE chips: each scene, and all of them pooled ("iceye")."""
    return score_sources(
        counts_by_source(model, card, [from_iceye(c) for c in iceye], [card.cut_off])
    )
