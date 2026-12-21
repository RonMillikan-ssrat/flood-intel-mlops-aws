"""Training the VV U-Net: the loop from notebook 02, as a function.

The order in which random numbers are drawn is kept exactly as in the notebook (torch seed, then
model initialisation; numpy generator for the epoch order, crop positions and augmentations), so
the same config on the same data and thread count reproduces the notebook's weights.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from floodintel.config import TrainConfig
from floodintel.inference import predict_chips
from floodintel.metrics import iou
from floodintel.model import ModelCard, UNet, save_checkpoint
from floodintel.scaling import DbScaling
from floodintel.sen1floods11 import ChipStack

log = logging.getLogger(__name__)

CUT_GRID = np.round(np.arange(0.1, 0.91, 0.05), 2)


@dataclass
class TrainResult:
    card: ModelCard
    history: list[dict[str, float]] = field(default_factory=list)
    valid_iou: float = float("nan")
    cut_sweep: dict[float, float] = field(default_factory=dict)
    minutes: float = 0.0


def masked_bce_dice(logits: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """BCE plus soft Dice, both over labelled pixels (m = 1) only."""
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m).sum()
    bce = bce / m.sum().clamp(min=1)
    p = torch.sigmoid(logits) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)
    return bce + dice


def _sample_batch(
    idx: NDArray[np.intp],
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    m: NDArray[np.float32],
    crop: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random crop, rotation by k*90 degrees and optional horizontal flip per chip."""
    xs, ys, ms = [], [], []
    size = x.shape[-1]
    for i in idx:
        r, c = rng.integers(0, size - crop + 1, size=2)
        sl = (slice(r, r + crop), slice(c, c + crop))
        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        aug = [np.rot90(a[i][sl], k) for a in (x, y, m)]
        if flip:
            aug = [a[:, ::-1] for a in aug]
        xs.append(aug[0])
        ys.append(aug[1])
        ms.append(aug[2])

    def to_t(a: list[NDArray[np.float32]]) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(np.stack(a)[:, None]))

    return to_t(xs), to_t(ys), to_t(ms)


def train(
    cfg: TrainConfig,
    data: ChipStack,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> TrainResult:
    """Train on the `train` split, select the epoch and cut-off on `valid`, save a checkpoint.

    The test split is not touched here; use `floodintel.evaluate` for that.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)

    tr, va = data.indices("train"), data.indices("valid")
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("need chips in both the train and valid splits")
    valid = data.valid
    scaling = DbScaling.from_percentiles(data.vv[tr][valid[tr]])
    x = scaling.apply(data.vv)
    y = (data.label == 1).astype(np.float32)
    m = valid.astype(np.float32)

    model = UNet(base=cfg.base_channels, depth=cfg.depth)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = int(np.ceil(len(tr) * cfg.crops_per_chip / cfg.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps)

    result = TrainResult(card=ModelCard(cfg.base_channels, cfg.depth, scaling, 0.5))
    best_iou, best_state, best_epoch = -1.0, model.state_dict(), -1
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(np.repeat(tr, cfg.crops_per_chip))
        losses = []
        for s in range(steps):
            xb, yb, mb = _sample_batch(
                order[s * cfg.batch : (s + 1) * cfg.batch], x, y, m, cfg.crop, rng
            )
            loss = masked_bce_dice(model(xb), yb, mb)
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]  # torch leaves it unannotated
            opt.step()
            sched.step()
            losses.append(loss.item())
        p_va = predict_chips(model, x[va])
        va_iou = iou(p_va > 0.5, data.label[va], valid[va])
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_iou": va_iou}
        result.history.append(row)
        log.info("epoch %d loss %.3f valid IoU %.3f", epoch, row["train_loss"], va_iou)
        if on_epoch:
            on_epoch(row)
        if va_iou > best_iou:
            best_iou, best_epoch = va_iou, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p_va = predict_chips(model, x[va])
    result.cut_sweep = {float(c): iou(p_va > c, data.label[va], valid[va]) for c in CUT_GRID}
    cut = max(result.cut_sweep, key=lambda c: result.cut_sweep[c])  # first maximum
    result.valid_iou = result.cut_sweep[cut]
    result.card = ModelCard(cfg.base_channels, cfg.depth, scaling, cut, best_epoch)
    result.minutes = (time.time() - t0) / 60
    save_checkpoint(cfg.model_path, model, result.card)
    return result
