"""Typed run configuration, loaded from TOML.

Plain frozen dataclasses, checked on load: an unknown key or a wrong type is an error naming
the key, not something discovered halfway through a 45-minute training run.
"""

from __future__ import annotations

import dataclasses
import tomllib
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    """Training the VV U-Net. Defaults reproduce notebook 02."""

    data_dir: str = "data/sen1floods11"
    model_path: str = "data/models/unet_vv_pkg.pt"  # not unet_vv.pt: notebook 02 writes that
    epochs: int = 40
    crop: int = 256  # random training crop size; chips are 512x512
    crops_per_chip: int = 2  # crops drawn from each training chip per epoch
    batch: int = 8
    base_channels: int = 16
    depth: int = 4
    lr: float = 2e-3  # peak learning rate of the one-cycle schedule
    weight_decay: float = 1e-4
    seed: int = 0
    threads: int | None = None  # None: all cores
    max_chips: int | None = None  # per split, for quick runs

    def __post_init__(self) -> None:
        if not 0 < self.crop <= 512 or self.crop % 2**self.depth:
            raise ValueError(f"crop must be in (0, 512] and a multiple of {2**self.depth}")
        for name in ("epochs", "crops_per_chip", "batch", "base_channels", "depth"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


@dataclass(frozen=True)
class JointTrainConfig:
    """Training one network on Sen1Floods11 and ICEYE chips together (ADR 0013)."""

    data_dir: str = "data/sen1floods11"
    iceye_dir: str = "data/iceye_chips"
    weights_path: str = "data/models/resnet18_imagenet.pth"  # downloaded if missing
    model_path: str = "data/models/resunet18_joint.pt"
    epochs: int = 24
    batch: int = 8
    sen1floods11_repeat: int = 2  # each flood-labelled chip this often per epoch
    lr: float = 5e-4  # peak learning rate of the new layers
    lr_pretrained: float = 1e-4  # and of the pretrained encoder
    weight_decay: float = 1e-3
    warm_up: float = 0.1  # share of the steps with rising learning rate
    average: float = 0.005  # weight of the newest step in the averaged weights that are kept
    # Random brightness of ICEYE chips: an offset and a trend along range, standard deviations in
    # dB. Scan-mode brightness is not comparable between scenes (docs/accuracy.md).
    offset_db: float = 3.0
    trend_db: float = 1.5
    clip_db: tuple[float, float] = (-28.0, 6.0)  # input scaling: covers both sensors
    bfloat16: bool = True  # about twice as fast on CPUs with AMX
    seed: int = 0
    threads: int | None = None
    max_chips: int | None = None  # per split and per scene, for quick runs

    def __post_init__(self) -> None:
        for name in ("epochs", "batch", "sen1floods11_repeat"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


@dataclass(frozen=True)
class IceyeConfig:
    """Calibrating and mapping an ICEYE GRD. Defaults match notebook 03, except `pad`."""

    target_spacing_m: float = 10.0  # block-average towards this pixel spacing
    target_looks: int = 4  # Sentinel-1 IW GRD has roughly 4-5 equivalent looks
    tile: int = 1024
    # Context around each tile. 64 since v0.1.0 (notebook 03 and phases 1-6 used 32): on three
    # ICEYE scenes it cut mask pixels that differ from an untiled run 16-55x for 11-15% more
    # time (docs/phases/06-orchestration.md). The U-Net's receptive field is +-94 px.
    pad: int = 64
    # sanity gates (see floodintel.iceye.check_calibration)
    max_dn_floor_ratio: float = 0.5  # 1st percentile / median of DN; ~0.12 for Rayleigh speckle
    sigma0_median_db_range: tuple[float, float] = (-20.0, -3.0)


def load_config[T](cls: type[T], path: str | Path | None = None, **overrides: Any) -> T:
    """Build `cls` from an optional TOML file plus keyword overrides (overrides win).

    Raises ValueError for unknown keys or values of the wrong type.
    """
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    values: dict[str, Any] = {}
    if path is not None:
        with open(path, "rb") as f:
            values.update(tomllib.load(f))
    values.update({k: v for k, v in overrides.items() if v is not None})

    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {unknown}; known: {sorted(known)}")
    for key, value in values.items():
        values[key] = _coerce(key, value, hints[key])
    obj: T = cls(**values)
    return obj


def _coerce(key: str, value: Any, hint: Any) -> Any:
    """Check `value` against a simple type hint, allowing int -> float and list -> tuple."""
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for a in args:
            if a is type(None):
                continue
            try:
                return _coerce(key, value, a)
            except ValueError:
                pass
        raise ValueError(f"{key}: {value!r} does not match {hint}")
    if origin is tuple:
        if not isinstance(value, list | tuple) or len(value) != len(args):
            raise ValueError(f"{key}: expected {len(args)} values, got {value!r}")
        return tuple(_coerce(key, v, a) for v, a in zip(value, args, strict=True))
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(hint, type) and (
        not isinstance(value, hint) or (hint is int and isinstance(value, bool))
    ):
        raise ValueError(f"{key}: expected {hint.__name__}, got {type(value).__name__} {value!r}")
    return value
