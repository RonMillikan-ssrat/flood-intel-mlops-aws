import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from floodintel.metrics import bootstrap_iou_diff, chip_counts, iou


def test_iou_by_hand() -> None:
    pred = np.array([1, 1, 0, 0, 1], bool)
    truth = np.array([1, 0, 1, 0, -1])
    mask = np.array([1, 1, 1, 1, 0], bool)  # last pixel unlabelled: ignored
    # intersection {0}, union {0, 1, 2}
    assert iou(pred, truth, mask) == pytest.approx(1 / 3)


def test_iou_nan_when_no_water_anywhere() -> None:
    z = np.zeros(4, bool)
    assert np.isnan(iou(z, np.zeros(4, int), np.ones(4, bool)))


def test_iou_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        iou(np.zeros(3, bool), np.zeros(4, int), np.ones(4, bool))


@given(
    arrays(np.bool_, 50),
    arrays(np.bool_, 50),
    arrays(np.bool_, 50),
)
def test_iou_is_bounded_and_symmetric(p: np.ndarray, t: np.ndarray, m: np.ndarray) -> None:
    a = iou(p, t.astype(int), m)
    b = iou(t, p.astype(int), m)
    if np.isnan(a):
        assert np.isnan(b)
    else:
        assert 0.0 <= a <= 1.0
        assert a == pytest.approx(b)


@given(st.integers(1, 6), st.integers(0, 2**32 - 1))
def test_chip_counts_pool_to_iou(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    p = rng.random((n, 8, 8)) > 0.5
    t = (rng.random((n, 8, 8)) > 0.6).astype(int)
    m = rng.random((n, 8, 8)) > 0.2
    expected = iou(p, t, m)
    got = chip_counts(p, t, m).pooled_iou()
    assert (np.isnan(expected) and np.isnan(got)) or got == pytest.approx(expected)


def test_bootstrap_is_paired_and_reproducible() -> None:
    rng = np.random.default_rng(0)
    t = (rng.random((30, 16, 16)) > 0.7).astype(int)
    m = np.ones_like(t, bool)
    good = t == 1
    good[:, 0, :4] = ~good[:, 0, :4]  # a few errors
    bad = rng.random((30, 16, 16)) > 0.5
    a, b = chip_counts(good, t, m), chip_counts(bad, t, m)
    r1 = bootstrap_iou_diff(a, b, n_resamples=300)
    r2 = bootstrap_iou_diff(a, b, n_resamples=300)
    assert r1 == r2
    assert r1.ci_low <= r1.diff <= r1.ci_high
    assert r1.ci_low > 0
    assert r1.p_not_better == 0.0


def test_bootstrap_rejects_unpaired() -> None:
    t = np.ones((2, 2, 2), int)
    m = np.ones((2, 2, 2), bool)
    a = chip_counts(t == 1, t, m)
    b = chip_counts(t[:1] == 1, t[:1], m[:1])
    with pytest.raises(ValueError, match="same chips"):
        bootstrap_iou_diff(a, b)
