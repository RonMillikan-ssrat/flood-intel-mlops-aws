"""The network trained on Sentinel-1 and ICEYE together (docs/adr/0013).

A U-Net whose encoder is a ResNet-18 pretrained on ImageNet photographs. Compared with
`model.UNet` it sees far more context, which ICEYE scenes need: at their steep viewing angles
the sea is often brighter than the land, so only shape and texture tell them apart.

Same contract as `model.UNet`: one channel of scaled VV in, one logit per pixel out, height and
width multiples of `multiple`. Inside:

- the encoder looks at 2x2 averages (~24 m, a quarter of the speckle variance), taken in linear
  power, as for any radar image; thin branches at full and half resolution keep edges sharp;
- the encoder's batch norm is frozen at its ImageNet statistics. The decoder has ordinary batch
  norm: without it (a per-pixel layer norm was tried) the decoder switched itself off early in
  training, all its features constant, and never recovered. Its statistics are measured once
  training is done (`train_joint.measure_norms`), because running averages lag behind.

The encoder is written out here (its parameter names are torchvision's) rather than imported:
torchvision would be a dependency of every job for these 40 lines.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from torch import nn

# torchvision's ResNet18_Weights.IMAGENET1K_V1; file names carry the start of the sha256
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


class FrozenBatchNorm(nn.Module):
    """Batch norm that always applies its stored statistics and is not trained."""

    weight: torch.Tensor
    bias: torch.Tensor
    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones(channels))
        self.register_buffer("bias", torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + 1e-5).rsqrt()
        shift = self.bias - self.running_mean * scale
        return x * scale[None, :, None, None] + shift[None, :, None, None]


class _Residual(nn.Module):
    """ResNet's basic block."""

    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = FrozenBatchNorm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = FrozenBatchNorm(cout)
        self.downsample: nn.Module | None = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), FrozenBatchNorm(cout)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


class _Encoder(nn.Module):
    """ResNet-18 without its classifier; returns the features at strides 2, 4, 8, 16, 32."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = FrozenBatchNorm(64)
        self.layer1 = nn.Sequential(_Residual(64, 64, 1), _Residual(64, 64, 1))
        self.layer2 = nn.Sequential(_Residual(64, 128, 2), _Residual(128, 128, 1))
        self.layer3 = nn.Sequential(_Residual(128, 256, 2), _Residual(256, 256, 1))
        self.layer4 = nn.Sequential(_Residual(256, 512, 2), _Residual(512, 512, 1))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        out = [x]
        x = F.max_pool2d(x, 3, 2, 1)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            out.append(x)
        return out


def _conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def _up(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


class ResUNet(nn.Module):
    """See the module docstring. `db_range` is the width of the input scaling in dB, needed to
    average in linear power."""

    multiple = 64
    # Context that tiled inference must give each tile, whatever `pad` is configured. This network
    # sees much further than v1's: with 64 px, up to 13% of the pixels along tile edges changed
    # class in ICEYE scenes, with 256 up to 2%, with 512 about as many as in mid-tile (0.1%).
    min_pad = 512
    # Average with the prediction for the image turned by 180 degrees: on the valid scenes this
    # cut the dry land marked as water from 5.0% to 4.2%, for twice the network time (ADR 0014).
    average_turned = True

    def __init__(self, db_range: float) -> None:
        super().__init__()
        self.log_range = db_range * math.log(10) / 10
        self.encoder = _Encoder()
        self.full = _conv(1, 8)
        self.coarse = _conv(1, 8)
        widths, skips = (128, 96, 64, 32), (256, 128, 64, 64)
        cin, blocks = 512, []
        for cout, skip in zip(widths, skips, strict=True):
            blocks.append(nn.Sequential(_conv(cin + skip, cout), _conv(cout, cout)))
            cin = cout
        self.decoder = nn.ModuleList(blocks)
        self.to_half = nn.Conv2d(cin, 16, 1)
        self.at_half = _conv(16 + 8, 16)
        self.to_full = nn.Conv2d(16, 8, 1)
        self.at_full = _conv(8 + 8, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % self.multiple or w % self.multiple:
            raise ValueError(f"input {h}x{w} is not a multiple of {self.multiple}; pad it first")
        power = torch.exp(x.float() * self.log_range)
        coarse = (torch.log(F.avg_pool2d(power, 2)) / self.log_range - 0.45) / 0.225
        fine = (x - 0.45) / 0.225  # about ImageNet's mean and standard deviation
        features = self.encoder(coarse.expand(-1, 3, -1, -1))
        y = features.pop()
        for block in self.decoder:
            y = block(torch.cat([_up(y), features.pop()], dim=1))
        y = self.at_half(torch.cat([_up(self.to_half(y)), self.coarse(coarse)], dim=1))
        y = self.at_full(torch.cat([_up(self.to_full(y)), self.full(fine)], dim=1))
        out: torch.Tensor = self.head(y)
        return out

    def new_parameters(self) -> Iterator[nn.Parameter]:
        """Everything but the pretrained encoder: these take larger training steps."""
        pretrained = {id(p) for p in self.encoder.parameters()}
        return (p for p in self.parameters() if id(p) not in pretrained)

    def load_imagenet(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        wanted = self.encoder.state_dict()
        self.encoder.load_state_dict({k: v for k, v in state.items() if k in wanted})


def download_weights(dst: str | Path) -> Path:
    """The ImageNet weights (45 MB), checked against their published hash."""
    path = Path(dst)
    if not path.exists():
        with urlopen(WEIGHTS_URL, timeout=120) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != WEIGHTS_SHA256:
            raise OSError(f"{WEIGHTS_URL}: sha256 {got}, expected {WEIGHTS_SHA256}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)
    return path
