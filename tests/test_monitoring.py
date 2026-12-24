"""Monitoring checks on synthetic map summaries (same shape as mapping writes them)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from floodintel import monitoring as m
from floodintel.cli import EXIT_ALERTS, EXIT_NO_PROFILE, main

MODEL = "models:/floodintel-unet-vv/1"


def summary(
    scene: str,
    sigma0: float = -8.0,
    water: float = 0.05,
    *,
    passed: bool = True,
    mapped: bool | None = None,
    model: str = MODEL,
    processor: str = "ICEYE_P_1.18.2",
    tile: int = 1024,
    pad: int = 64,
) -> dict[str, Any]:
    mapped = passed if mapped is None else mapped
    s: dict[str, Any] = {
        "calibration": {
            "scene_id": scene,
            "processor": processor,
            "median_sigma0_db": sigma0 + 0.2,
            "dn_p1_over_median": 0.1,
            "passed": passed,
            "reasons": [] if passed else ["median out of range"],
        },
        "mapped": mapped,
        "model_resolved": model,
        "tile": tile,
        "pad": pad,
    }
    if mapped:
        s |= {
            "median_sigma0_db": sigma0,
            "water_frac_unet": water,
            "water_frac_threshold": water * 1.5,
            "agreement_iou": 0.5,
        }
    return s


def reference(n: int = 30, seed: int = 0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = [
        summary(f"R{i}", float(rng.normal(-8, 2)), float(rng.uniform(0.01, 0.1))) for i in range(n)
    ]
    return [*rows, summary("BAD", 13.0, passed=False)]  # one gate rejection


@pytest.fixture
def profile() -> m.Profile:
    return m.build_profile(reference(), "ref")


def checks(report: m.Report, severity: str | None = None) -> list[str]:
    return [f.check for f in report.findings if severity in (None, f.severity)]


# ----------------------------------------------------------------- features and profile


def test_features_by_scene_state() -> None:
    assert set(m.features(summary("a"))) == set(m.FEATURES)
    assert set(m.features(summary("a", mapped=False))) == set(m.INPUT_FEATURES)
    assert m.features(summary("a", passed=False)) == {}  # counted by the gate rate only


def test_profile(profile: m.Profile) -> None:
    assert (profile.scenes, profile.mapped, profile.model_resolved) == (31, 30, MODEL)
    assert profile.gate_pass_rate == pytest.approx(30 / 31)
    vals = profile.values["water_frac_unet"]
    assert len(vals) == 30
    assert vals == sorted(vals)
    assert len(profile.values["calibrated_median_sigma0_db"]) == 30  # not the rejected one
    assert profile.canaries["R0"]["setup"] == [1024, 64]
    assert m.Profile.from_dict(json.loads(json.dumps(profile.to_dict()))) == profile


def test_profile_needs_one_model_and_some_scenes() -> None:
    with pytest.raises(ValueError, match="several models"):
        m.build_profile([summary("a"), summary("b", model="models:/x/2")], "ref")
    with pytest.raises(ValueError, match="no summaries"):
        m.build_profile([], "ref")


# ----------------------------------------------------------------- statistics


def test_ks_statistic() -> None:
    assert m.ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0
    assert m.ks_statistic([1, 2], [3, 4]) == 1.0
    assert m.ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]) == 0.5


def test_ks_permutation_p() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 40).tolist()
    _, p_same = m.ks_permutation_p(rng.normal(0, 1, 20).tolist(), ref, n=500)
    d, p_far = m.ks_permutation_p(rng.normal(3, 1, 20).tolist(), ref, n=500)
    assert p_same > 0.05
    assert d > 0.8
    assert p_far == pytest.approx(1 / 501)  # no permutation as extreme


def test_binomial_tail() -> None:
    assert m.binomial_tail(0, 5, 0.3) == pytest.approx(1.0)
    assert m.binomial_tail(2, 2, 0.5) == pytest.approx(0.25)
    assert m.binomial_tail(3, 3, 0.1) == pytest.approx(0.001)


# ----------------------------------------------------------------- checks


def test_in_range_window_is_clean(profile: m.Profile) -> None:
    rep = m.check([summary("N1", -8.0, 0.05), summary("N2", -7.0, 0.04)], profile)
    assert rep.findings == []
    assert (rep.scenes, rep.mapped, rep.models) == (2, 2, [MODEL])


def test_out_of_range_and_new_processor_warn(profile: m.Profile) -> None:
    rep = m.check([summary("N1", -30.0, 0.05, processor="ICEYE_P_2.0")], profile)
    assert rep.alerts == []
    assert "processor" in checks(rep, "warn")
    assert "calibrated_median_sigma0_db" in {f.feature for f in rep.findings if f.check == "range"}


@pytest.mark.parametrize("name", list(m.FEATURES))
def test_range_allows_float_noise_only(profile: m.Profile, name: str) -> None:
    def window(v: float) -> dict[str, Any]:
        s = summary("N1", -8.0, 0.05)
        if name in m.INPUT_FEATURES:
            s["calibration"][m.INPUT_FEATURES[name][1]] = v
        else:
            s[name] = v
        return s

    lo, hi = profile.values[name][0], profile.values[name][-1]
    tol = m.RANGE_TOL[name]
    for v in (lo - tol / 2, hi + tol / 2):
        assert m.check([window(v)], profile).findings == []
    for v in (lo - 2 * tol, hi + 2 * tol):
        assert [f.feature for f in m.check([window(v)], profile).findings] == [name]


def test_canary_same_model_must_match(profile: m.Profile) -> None:
    ref = next(s for s in reference() if s["calibration"]["scene_id"] == "R3")
    assert m.check([ref], profile).findings == []  # exactly the same answer
    noisy = ref | {"water_frac_unet": ref["water_frac_unet"] + 5e-5}
    assert m.check([noisy], profile).findings == []  # within the tolerance
    changed = ref | {"water_frac_unet": ref["water_frac_unet"] + 0.01}
    rep = m.check([changed], profile)
    assert checks(rep, "alert") == ["canary"]
    assert rep.alerts[0].scene == "R3"
    recalibrated = ref | {"median_sigma0_db": ref["median_sigma0_db"] + 0.05}
    assert [f.feature for f in m.check([recalibrated], profile).alerts] == ["median_sigma0_db"]


def test_canary_needs_the_same_setup(profile: m.Profile) -> None:
    ref = next(s for s in reference() if s["calibration"]["scene_id"] == "R3")
    other_pad = ref | {"pad": 32, "water_frac_unet": ref["water_frac_unet"] + 0.01}
    assert "canary" not in checks(m.check([other_pad], profile))


def test_new_model_is_information_with_its_change(profile: m.Profile) -> None:
    ref = next(s for s in reference() if s["calibration"]["scene_id"] == "R3")
    new = ref | {"model_resolved": "models:/floodintel-unet-vv/2", "water_frac_unet": 0.0}
    rep = m.check([new], profile)
    assert rep.alerts == []
    info = [f for f in rep.findings if f.severity == "info"]
    assert [f.check for f in info] == ["model", "model"]
    assert info[1].value == pytest.approx(-ref["water_frac_unet"])


def test_shift_needs_a_long_window(profile: m.Profile) -> None:
    short = [summary(f"N{i}", -8.0 + 0.1 * i, 0.08) for i in range(m.MIN_WINDOW_FOR_SHIFT - 1)]
    assert "shift" not in checks(m.check(short, profile))
    long = [summary(f"N{i}", -3.0 + 0.01 * i, 0.05) for i in range(m.MIN_WINDOW_FOR_SHIFT)]
    rep = m.check(long, profile)
    shifted = {f.feature for f in rep.alerts if f.check == "shift"}
    assert {"calibrated_median_sigma0_db"} <= shifted


def test_gate_rate(profile: m.Profile) -> None:
    one_bad = [summary("N1", passed=False), *[summary(f"N{i}") for i in range(2, 6)]]
    assert "gate_rate" not in checks(m.check(one_bad, profile))  # 1 in 5: plausible enough
    three_bad = [summary(f"B{i}", passed=False) for i in range(3)]
    assert checks(m.check(three_bad, profile), "alert") == ["gate_rate"]


def test_message_lists_alerts_and_warnings(profile: m.Profile) -> None:
    rep = m.check([summary(f"B{i}", -30.0, passed=False) for i in range(3)], profile)
    text = m.message(rep)
    assert text.startswith("floodintel monitoring: 1 alert(s), 0 warning(s) for 3 scene(s)")
    assert "[alert] gate_rate" in text


# ----------------------------------------------------------------- loading


def write(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return str(path)


def test_load_summaries_from_files_and_reports(tmp_path: Path) -> None:
    a = write(tmp_path / "maps/A/water_floodintel-unet-vv-v1.json", summary("A"))
    b = write(tmp_path / "maps/B/water_floodintel-unet-vv-v1.json", summary("B"))
    cloud_report = write(
        tmp_path / "runs/r/report.json",
        {"rows": [{"scene": "C", **summary("C")}, {"scene": "D", "error": "boom"}]},
    )
    airflow_report = write(tmp_path / "airflow/report.json", {"scenes": [{"summary": a}]})
    other = write(tmp_path / "profile.json", {"name": "ref", "values": {}})
    got = m.load_summaries([b, cloud_report, airflow_report, other])
    assert [m.scene_id(s) for s in got] == ["B", "C", "A"]


def test_summary_paths_finds_map_summaries_in_directories(tmp_path: Path) -> None:
    a = write(tmp_path / "maps/A/water_floodintel-unet-vv-v1.json", summary("A"))
    write(tmp_path / "maps/A/notes.json", {})
    direct = write(tmp_path / "x.json", summary("X"))
    assert m.summary_paths([str(tmp_path / "maps"), direct]) == [a, direct]


# ----------------------------------------------------------------- CLI


class Hook(BaseHTTPRequestHandler):
    received: list[dict[str, Any]] = []  # noqa: RUF012

    def do_POST(self) -> None:
        n = int(self.headers["Content-Length"])
        Hook.received.append(json.loads(self.rfile.read(n)))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args: Any) -> None:
        pass


def test_cli_profile_check_exit_codes_and_webhook(tmp_path: Path) -> None:
    for s in reference():
        write(tmp_path / f"ref/{m.scene_id(s)}/water_floodintel-unet-vv-v1.json", s)
    prof = tmp_path / "profile.json"
    assert (
        main(["monitor", "profile", str(tmp_path / "ref"), "--name", "ref", "--out", str(prof)])
        == 0
    )
    assert json.loads(prof.read_text())["mapped"] == 30

    good = write(tmp_path / "new/good.json", summary("N1"))
    out = tmp_path / "report.json"
    args = ["monitor", "check", good, "--profile", str(prof), "--out", str(out)]
    assert main(args) == 0
    assert json.loads(out.read_text())["counts"] == {"alert": 0, "warn": 0, "info": 0}

    server = HTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/hook"
    bad = [write(tmp_path / f"new/b{i}.json", summary(f"B{i}", passed=False)) for i in range(3)]
    Hook.received.clear()
    try:
        assert main(["monitor", "check", *bad, "--profile", str(prof), "--webhook", url]) == (
            EXIT_ALERTS
        )
    finally:
        server.shutdown()
        server.server_close()
    assert len(Hook.received) == 1
    assert "gate_rate" in Hook.received[0]["text"]

    # an unreachable webhook is logged; the exit code still reports the alerts
    unreachable = ["--webhook", f"http://127.0.0.1:{server.server_port}/gone"]
    assert main(["monitor", "check", *bad, "--profile", str(prof), *unreachable]) == EXIT_ALERTS

    missing = ["monitor", "check", good, "--profile", str(tmp_path / "none.json")]
    assert main(missing) == EXIT_NO_PROFILE
    (tmp_path / "empty").mkdir()
    assert main(["monitor", "check", str(tmp_path / "empty"), "--profile", str(prof)]) == 2
    no_scenes = write(tmp_path / "airflow/report.json", {"scenes": []})  # a day without any
    assert main(["monitor", "check", no_scenes, "--profile", str(prof), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["scenes"] == 0


def test_committed_profile_loads() -> None:
    """The versioned reference (make monitor-profile) still matches the Profile fields."""
    path = Path(__file__).parents[1] / "monitoring" / "profile-backfill1.json"
    p = m.Profile.from_dict(json.loads(path.read_text()))
    assert p.model_resolved == "models:/floodintel-unet-vv/1"
    assert (p.scenes, p.mapped) == (41, 29)
    assert set(p.values) == set(m.FEATURES)
