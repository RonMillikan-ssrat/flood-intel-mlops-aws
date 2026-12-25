"""Running a dense model over an image of any size, tile by tile.

The tiling logic is separate from the model: `predict_tiled` takes any function that maps a
2-D float array to a same-shaped array. That makes the bookkeeping testable with a trivial
function, and keeps the U-Net-specific part (padding to a multiple of 16) in one small place.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from numpy.typing import NDArray

from floodintel.model import WaterNet
from floodintel.scaling import DbScaling

TileFn = Callable[[NDArray[np.float32]], NDArray[np.float32]]


def predict_tiled(
    image: NDArray[np.float32], fn: TileFn, tile: int = 1024, pad: int = 32
) -> NDArray[np.float32]:
    """Apply `fn` to overlapping tiles and keep each tile's centre.

    Every output pixel comes from exactly one tile, and inside that tile it had up to `pad`
    pixels of real context on each side (less only at the image border). `fn` receives tiles of
    varying shape, at most (tile + 2*pad) square.
    """
    if tile <= 0 or pad < 0:
        raise ValueError("tile must be positive and pad non-negative")
    h, w = image.shape
    out = np.empty((h, w), np.float32)
    for r in range(0, h, tile):
        for c in range(0, w, tile):
            r0, c0 = max(r - pad, 0), max(c - pad, 0)
            r1, c1 = min(r + tile + pad, h), min(c + tile + pad, w)
            y = fn(image[r0:r1, c0:c1])
            if y.shape != (r1 - r0, c1 - c0):
                raise ValueError(f"fn changed the tile shape: {(r1 - r0, c1 - c0)} -> {y.shape}")
            th, tw = min(tile, h - r), min(tile, w - c)
            out[r : r + th, c : c + tw] = y[r - r0 : r - r0 + th, c - c0 : c - c0 + tw]
    return out


def probability(model: WaterNet, x: torch.Tensor) -> torch.Tensor:
    """Water probability for a batch (N, 1, H, W). If the model asks for it (`average_turned`),
    the logits are averaged with those for the images turned by 180 degrees."""
    logits = model(x)
    if model.average_turned:
        logits = (logits + model(x.flip(2, 3)).flip(2, 3)) / 2
    return torch.sigmoid(logits)


def unet_tile_fn(model: WaterNet) -> TileFn:
    """Wrap a U-Net as a TileFn: reflect-pad to a multiple of 2**depth, sigmoid, crop back."""
    m = model.multiple

    @torch.no_grad()
    def fn(x: NDArray[np.float32]) -> NDArray[np.float32]:
        h, w = x.shape
        xp = np.pad(x, ((0, (-h) % m), (0, (-w) % m)), mode="reflect")
        prob = probability(model, torch.from_numpy(np.ascontiguousarray(xp))[None, None])
        return prob[0, 0, :h, :w].numpy().astype(np.float32)

    return fn


def water_probability(
    model: WaterNet,
    scaling: DbScaling,
    vv_db: NDArray[np.floating],
    tile: int = 1024,
    pad: int = 32,
) -> NDArray[np.float32]:
    """Water probability per pixel for a VV dB image. NaN pixels get probability NaN.

    `pad` is raised to the model's own minimum, `model.min_pad`."""
    model.eval()
    pad = max(pad, model.min_pad)
    prob = predict_tiled(scaling.apply(vv_db), unet_tile_fn(model), tile=tile, pad=pad)
    prob[~np.isfinite(vv_db)] = np.nan
    return prob


@torch.no_grad()
def predict_chips(
    model: WaterNet, x_scaled: NDArray[np.float32], batch: int = 8
) -> NDArray[np.float32]:
    """Probabilities for a stack of already-scaled chips (N, H, W), as in notebook 02."""
    model.eval()
    out = []
    for i in range(0, len(x_scaled), batch):
        t = torch.from_numpy(np.ascontiguousarray(x_scaled[i : i + batch])[:, None])
        out.append(probability(model, t)[:, 0].numpy())
    return np.concatenate(out).astype(np.float32)
