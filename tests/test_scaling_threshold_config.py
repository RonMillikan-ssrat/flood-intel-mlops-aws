from pathlib import Path

import numpy as np
import pytest

from floodintel.config import IceyeConfig, TrainConfig, load_config
from floodintel.scaling import DbScaling
from floodintel.threshold import ThresholdModel, tune_threshold

# ----------------------------------------------------------------- scaling


def test_scaling_clips_maps_and_fills_nan() -> None:
    s = DbScaling(-25.0, -5.0)
    x = np.array([-40.0, -25.0, -15.0, -5.0, 3.0, np.nan])
    np.testing.assert_allclose(s.apply(x), [0, 0, 0.5, 1, 1, 0])
    assert s.apply(x).dtype == np.float32


def test_scaling_from_percentiles_ignores_nan() -> None:
    x = np.concatenate([np.linspace(-30, 0, 1001), [np.nan] * 50])
    s = DbScaling.from_percentiles(x, 0, 100)
    assert (s.lo, s.hi) == (-30.0, 0.0)


@pytest.mark.parametrize(("lo", "hi"), [(0.0, 0.0), (1.0, -1.0), (np.nan, 0.0)])
def test_scaling_rejects_bad_range(lo: float, hi: float) -> None:
    with pytest.raises(ValueError, match="finite lo < hi"):
        DbScaling(lo, hi)


# ----------------------------------------------------------------- threshold


def test_threshold_predict_nan_is_not_water() -> None:
    m = ThresholdModel(-16.75)
    np.testing.assert_array_equal(m.predict(np.array([-20.0, -10.0, np.nan])), [True, False, False])


def test_tune_threshold_finds_separating_value() -> None:
    rng = np.random.default_rng(0)
    truth = (rng.random(5000) < 0.2).astype(int)
    vv = np.where(truth == 1, rng.normal(-22, 1, 5000), rng.normal(-9, 1, 5000))
    model, curve = tune_threshold(vv, truth, np.ones(5000, bool))
    assert -19 < model.db < -12
    assert np.nanmax(curve) > 0.99


# ----------------------------------------------------------------- config


def test_config_defaults_match_notebook_02() -> None:
    c = TrainConfig()
    assert (c.epochs, c.crop, c.crops_per_chip, c.batch, c.base_channels, c.lr, c.seed) == (
        40,
        256,
        2,
        8,
        16,
        2e-3,
        0,
    )


def test_config_from_toml_with_overrides(tmp_path: Path) -> None:
    p = tmp_path / "t.toml"
    p.write_text('epochs = 3\nlr = 1\ndata_dir = "x"\n')
    c = load_config(TrainConfig, p, epochs=5, seed=None)
    assert c.epochs == 5  # override wins
    assert c.lr == 1.0
    assert isinstance(c.lr, float)
    assert c.data_dir == "x"
    assert c.seed == 0  # None override means "not given"


def test_config_unknown_key(tmp_path: Path) -> None:
    p = tmp_path / "t.toml"
    p.write_text("epoch = 3\n")
    with pytest.raises(ValueError, match="unknown TrainConfig keys: \\['epoch'\\]"):
        load_config(TrainConfig, p)


@pytest.mark.parametrize(
    ("key", "value"), [("epochs", "40"), ("epochs", 1.5), ("epochs", True), ("lr", "fast")]
)
def test_config_wrong_type(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        load_config(TrainConfig, **{key: value})


def test_config_tuple_and_optional() -> None:
    c = load_config(IceyeConfig, sigma0_median_db_range=[-25, -1])
    assert c.sigma0_median_db_range == (-25.0, -1.0)
    assert load_config(TrainConfig, threads=2).threads == 2
    with pytest.raises(ValueError, match="sigma0_median_db_range"):
        load_config(IceyeConfig, sigma0_median_db_range=[1])


def test_config_validates_values() -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        TrainConfig(crop=100)
    with pytest.raises(ValueError, match="epochs"):
        TrainConfig(epochs=0)
