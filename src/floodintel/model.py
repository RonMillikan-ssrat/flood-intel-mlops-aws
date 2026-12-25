"""The VV U-Net from notebook 02, and its checkpoint format.

A checkpoint is the weights *plus* everything needed to use them correctly: the architecture
size, the input scaling and the probability cut-off. Loading checks a format version, so a file
written by an incompatible version fails loudly instead of producing quietly wrong masks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from floodintel.resunet import ResUNet
from floodintel.scaling import DbScaling

# 1: UNet, the only architecture until 0.4.0 (still written for it, so old releases can read it)
# 2: the card names the architecture
CHECKPOINT_FORMATS = (1, 2)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Plain U-Net (Ronneberger et al., 2015): `depth` poolings, channels doubling per level.

    Input (N, 1, H, W) with H and W divisible by 2**depth; output one logit per pixel.
    The module layout matches notebook 02, so its state dicts load unchanged.
    """

    def __init__(self, in_channels: int = 1, base: int = 16, depth: int = 4) -> None:
        super().__init__()
        ch = [base * 2**i for i in range(depth + 1)]
        self.depth = depth
        self.down = nn.ModuleList(
            [_block(in_channels, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(depth)]
        )
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))]
        )
        self.dec = nn.ModuleList([_block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    min_pad = 0  # tiled inference uses the configured `pad` as it is
    average_turned = False  # see `inference.probability`

    @property
    def multiple(self) -> int:
        """Input height and width must be multiples of this."""
        return int(2**self.depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % self.multiple or w % self.multiple:
            raise ValueError(f"input {h}x{w} is not a multiple of {self.multiple}; pad it first")
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec, strict=True):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        out: torch.Tensor = self.head(x)
        return out


WaterNet = UNet | ResUNet  # what a checkpoint can hold


@dataclass(frozen=True)
class ModelCard:
    """What a checkpoint promises about how to use the weights."""

    base_channels: int  # of a "unet"; unused by a "resunet18"
    depth: int
    scaling: DbScaling
    cut_off: float
    best_epoch: int | None = None
    arch: str = "unet"  # or "resunet18"

    def build(self) -> WaterNet:
        """A network of this card's shape, not trained."""
        if self.arch == "unet":
            return UNet(base=self.base_channels, depth=self.depth)
        if self.arch == "resunet18":
            return ResUNet(self.scaling.hi - self.scaling.lo)
        raise ValueError(f"unknown architecture {self.arch!r}")


def save_checkpoint(path: str | Path, model: WaterNet, card: ModelCard) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = asdict(card)
    if card.arch == "unet":
        del fields["arch"]
    payload: dict[str, Any] = {
        "format": 1 if card.arch == "unet" else 2,
        "card": fields,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path) -> tuple[WaterNet, ModelCard]:
    """Load weights and card; the model is returned in eval mode on CPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") not in CHECKPOINT_FORMATS:
        raise ValueError(
            f"{path}: checkpoint format {payload.get('format')!r}, expected one of "
            f"{CHECKPOINT_FORMATS}"
        )
    c = payload["card"]
    card = ModelCard(
        base_channels=int(c["base_channels"]),
        depth=int(c["depth"]),
        scaling=DbScaling(**c["scaling"]),
        cut_off=float(c["cut_off"]),
        best_epoch=c.get("best_epoch"),
        arch=str(c.get("arch", "unet")),
    )
    model = card.build()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, card


def load_notebook_checkpoint(path: str | Path) -> tuple[UNet, ModelCard]:
    """Read the phase 1 notebook 02 file (`unet_vv.pt`) and convert it to a ModelCard.

    Kept so the model trained in phase 1 can be evaluated with the package code.
    """
    nb = torch.load(path, map_location="cpu", weights_only=True)
    card = ModelCard(
        base_channels=int(nb["base_ch"]),
        depth=4,
        scaling=DbScaling(float(nb["db_lo"]), float(nb["db_hi"])),
        cut_off=float(nb["cut"]),
        best_epoch=int(nb["best_epoch"]),
    )
    model = UNet(base=card.base_channels, depth=card.depth)
    model.load_state_dict(nb["state_dict"])
    model.eval()
    return model, card
