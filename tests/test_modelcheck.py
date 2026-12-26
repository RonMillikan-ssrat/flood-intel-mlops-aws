"""Model smoke test: each check fails for the defect it is there to catch."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from floodintel.model import ModelCard, UNet
from floodintel.modelcheck import (
    ModelCheckReport,
    ProbFn,
    check_model,
    iceye_scenes,
    patchwork_scene,
    run_checks,
    speckle_scene,
)
from floodintel.scaling import DbScaling

CARD = ModelCard(base_channels=4, depth=2, scaling=DbScaling(-25.0, 0.0), cut_off=0.5)


def ideal(vv: NDArray[np.float32], tile: int, pad: int) -> NDArray[np.float32]:
    """A perfect thresholder: dark is water, NaN stays NaN."""
    with np.errstate(over="ignore"):
        return np.asarray(1 / (1 + np.exp(vv + 16.75)), dtype=np.float32)


def failed(report: ModelCheckReport) -> set[str]:
    return set(report.failed)


def test_ideal_model_passes_everything() -> None:
    r = run_checks(ideal, CARD)
    assert r.passed, r.to_dict()
    assert {c.name for c in r.checks} == {
        "card",
        "shape",
        "nan_in_nan_out",
        "probability_range",
        "deterministic",
        "dark_is_water",
        "bright_is_land",
        "tile_seam_flips",
    }


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        (lambda vv, t, p: ideal(vv, t, p)[:-1], {"shape"}),
        (lambda vv, t, p: np.nan_to_num(ideal(vv, t, p), nan=0.5), {"nan_in_nan_out"}),
        (lambda vv, t, p: ideal(vv, t, p) * 2 - 0.5, {"probability_range"}),
        (
            lambda vv, t, p: ideal(vv, t, p) * np.float32(np.random.default_rng().uniform(0.9, 1)),
            {"deterministic"},
        ),
        (lambda vv, t, p: 1 - ideal(vv, t, p), {"dark_is_water", "bright_is_land"}),  # inverted
        (
            lambda vv, t, p: np.where(np.isnan(vv), np.nan, 0.9).astype(np.float32),
            {"bright_is_land"},
        ),
    ],
    ids=["cropped", "nan-filled", "logits", "random", "inverted", "constant"],
)
def test_each_defect_is_caught(defect: ProbFn, expected: set[str]) -> None:
    assert failed(run_checks(defect, CARD)) == expected


# ----------------------------------------------------------------- networks trained on ICEYE

ICEYE_CARD = dataclasses.replace(CARD, arch="resunet18", scaling=DbScaling(-28.0, 6.0))


def by_features(vv: NDArray[np.float32], tile: int, pad: int) -> NDArray[np.float32]:
    """What such a network has learned, told from the packaged chips it is shown: their sea is
    water, their land is not, and a scene without features is water however bright it is."""
    db, water = iceye_scenes()
    land = any(np.array_equal(vv, s, equal_nan=True) for s in db[~water])
    return np.where(np.isfinite(vv), 0.1 if land else 0.9, np.nan).astype(np.float32)


def test_iceye_scenes_are_real_land_and_sea() -> None:
    db, water = iceye_scenes()
    assert db.shape == (5, 512, 512)
    assert water.sum() == 3
    assert (np.isfinite(db).mean((1, 2)) > 0.99).all()
    medians = np.nanmedian(db, (1, 2))
    # brightness does not separate them: that is why "bright is land" fails on ICEYE
    assert medians[water].max() > medians[~water].min()


def test_plain_bright_scenes_may_be_water_for_a_network_trained_on_iceye() -> None:
    r = run_checks(by_features, ICEYE_CARD)
    assert r.passed, r.to_dict()
    bright = next(c for c in r.checks if c.name == "bright_is_land")
    assert (bright.passed, bright.gating, bright.value) == (False, False, 1.0)
    assert failed(run_checks(by_features, CARD)) == {"bright_is_land"}  # still gates the U-Net


@pytest.mark.parametrize(
    ("prob", "expected"),
    [
        (lambda vv, t, p: ideal(vv, t, p) * 0 + 0.9, {"iceye_land_is_land"}),
        (lambda vv, t, p: ideal(vv, t, p) * 0 + 0.1, {"dark_is_water", "iceye_sea_is_water"}),
        (
            lambda vv, t, p: 1 - by_features(vv, t, p),
            {"dark_is_water", "iceye_land_is_land", "iceye_sea_is_water"},
        ),
    ],
    ids=["all water", "no water", "inverted"],
)
def test_broken_networks_still_fail(prob: ProbFn, expected: set[str]) -> None:
    assert failed(run_checks(prob, ICEYE_CARD)) == expected


def test_contract_only_skips_behaviour() -> None:
    inverted: ProbFn = lambda vv, t, p: 1 - ideal(vv, t, p)  # noqa: E731
    r = run_checks(inverted, CARD, behaviour=False)
    assert r.passed
    assert not any(c.kind == "behaviour" for c in r.checks)


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        # nothing can exceed a cut-off of 1, so the dark scene fails as well
        (dataclasses.replace(CARD, cut_off=1.0), {"card", "dark_is_water"}),
        (dataclasses.replace(CARD, scaling=DbScaling(-25.0, 80.0)), {"card"}),
    ],
)
def test_bad_card_fails(card: ModelCard, expected: set[str]) -> None:
    assert failed(run_checks(ideal, card)) == expected


def test_tiling_is_reported_not_gated() -> None:
    """A function that looks at the tile's mean changes with tiling; that is reported only."""

    def tile_dependent(vv: NDArray[np.float32], tile: int, pad: int) -> NDArray[np.float32]:
        out = np.empty_like(vv)
        for r in range(0, vv.shape[0], tile):
            for c in range(0, vv.shape[1], tile):
                block = vv[r : r + tile, c : c + tile]
                out[r : r + tile, c : c + tile] = ideal(block - np.nanmean(block) - 15, tile, pad)
        return out

    r = run_checks(tile_dependent, CARD, behaviour=False)
    seam = next(c for c in r.checks if c.name == "tile_seam_flips")
    assert float(seam.value) > 0.01
    assert not seam.gating
    assert r.passed


def test_real_unet_meets_the_contract() -> None:
    """An untrained U-Net through the real inference path: contract holds, behaviour need not."""
    torch.manual_seed(0)
    model = UNet(base=4, depth=2).eval()
    r = check_model(model, CARD, tile=128, pad=16)
    contract = {c.name: c.passed for c in r.checks if c.kind == "contract"}
    assert all(contract.values()), contract


def test_an_untrained_joint_network_meets_the_contract_and_no_more() -> None:
    torch.manual_seed(0)
    r = check_model(ICEYE_CARD.build(), ICEYE_CARD, tile=512, pad=16)
    assert all(c.passed for c in r.checks if c.kind == "contract"), r.to_dict()
    assert not r.passed


def test_scenes_are_speckled_around_the_mean() -> None:
    x = speckle_scene(-20.0, (400, 400))
    lin = 10 ** (x / 10)
    assert 10 * np.log10(lin.mean()) == pytest.approx(-20.0, abs=0.1)  # mean intensity kept
    assert lin.std() / lin.mean() == pytest.approx(0.5, abs=0.02)  # 4 looks: 1/sqrt(4)
    p = patchwork_scene((120, 130))
    assert p.shape == (120, 130)
    assert np.isfinite(p).all()
