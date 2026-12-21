"""Command-line interface: `floodintel <command>`.

    floodintel data download            fetch Sen1Floods11 chips
    floodintel baseline                 tune the VV threshold on train, score it on test
    floodintel train [--config F]       train the U-Net (≈47 min on 4 CPU cores)
    floodintel evaluate --model F       U-Net vs threshold on the test split
    floodintel iceye check GRD...       calibration gates, no full read
    floodintel iceye map GRD --model F  calibrate, run both methods, write a GeoTIFF

Every command prints a JSON result on stdout (logs go to stderr), so results can be piped or
saved and compared between runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from floodintel import __version__

log = logging.getLogger("floodintel")

EXIT_GATE_FAILED = 3


def _emit(obj: Any, out: str | None) -> None:
    text = json.dumps(obj, indent=2, default=float)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n")
    print(text)


def _threshold_from(args: argparse.Namespace, data_dir: str) -> Any:
    from floodintel import sen1floods11
    from floodintel.threshold import ThresholdModel, tune_threshold

    if args.threshold_db is not None:
        return ThresholdModel(args.threshold_db)
    tr = sen1floods11.load(data_dir, ("train",))
    return tune_threshold(tr.vv, tr.label, tr.valid)[0]


def cmd_data_download(args: argparse.Namespace) -> int:
    from floodintel import sen1floods11

    n = sen1floods11.download(args.data_dir, max_per_split=args.max_chips)
    _emit({"data_dir": args.data_dir, "chips": n}, None)
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    from floodintel import sen1floods11
    from floodintel.metrics import iou
    from floodintel.threshold import tune_threshold

    data = sen1floods11.load(args.data_dir, ("train", "test"))
    tr, te = data.indices("train"), data.indices("test")
    valid = data.valid
    model, _ = tune_threshold(data.vv[tr], data.label[tr], valid[tr])
    result = {
        "threshold_tuned_vv_db": model.db,
        "test_iou_tuned": iou(model.predict(data.vv[te]), data.label[te], valid[te]),
        "n_train": len(tr),
        "n_test": len(te),
    }
    _emit(result, args.out)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from floodintel import sen1floods11
    from floodintel.config import TrainConfig, load_config
    from floodintel.train import train

    cfg = load_config(
        TrainConfig,
        args.config,
        data_dir=args.data_dir,
        model_path=args.model,
        epochs=args.epochs,
        max_chips=args.max_chips,
        seed=args.seed,
    )
    data = sen1floods11.load(cfg.data_dir, ("train", "valid"), cfg.max_chips)
    res = train(cfg, data)
    _emit(
        {
            "model_path": cfg.model_path,
            "best_epoch": res.card.best_epoch,
            "cut_off": res.card.cut_off,
            "valid_iou": res.valid_iou,
            "input_clip_db": [res.card.scaling.lo, res.card.scaling.hi],
            "minutes": res.minutes,
            "history": res.history,
        },
        args.out,
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from floodintel import sen1floods11
    from floodintel.evaluate import evaluate
    from floodintel.model import load_checkpoint, load_notebook_checkpoint

    loader = load_notebook_checkpoint if args.notebook_checkpoint else load_checkpoint
    model, card = loader(args.model)
    threshold = _threshold_from(args, args.data_dir)
    data = sen1floods11.load(args.data_dir, (args.split,), args.max_chips)
    ev = evaluate(model, card, threshold, data, split=args.split)
    _emit(ev.to_dict(), args.out)
    return 0


def cmd_iceye_check(args: argparse.Namespace) -> int:
    from floodintel.config import IceyeConfig, load_config
    from floodintel.iceye import check_calibration

    cfg = load_config(IceyeConfig, args.config)
    reports = [check_calibration(p, cfg).to_dict() for p in args.grd]
    _emit(reports, args.out)
    return 0 if all(r["passed"] for r in reports) else EXIT_GATE_FAILED


def cmd_iceye_map(args: argparse.Namespace) -> int:
    from floodintel.config import IceyeConfig, load_config
    from floodintel.iceye import calibrate, check_calibration, write_water_map
    from floodintel.inference import water_probability
    from floodintel.model import load_checkpoint, load_notebook_checkpoint
    from floodintel.threshold import ThresholdModel

    cfg = load_config(IceyeConfig, args.config)
    report = check_calibration(args.grd, cfg)
    if not report.passed and not args.force:
        log.error("calibration gate failed: %s (use --force to map anyway)", report.reasons)
        _emit({"calibration": report.to_dict(), "mapped": False}, args.out_json)
        return EXIT_GATE_FAILED
    loader = load_notebook_checkpoint if args.notebook_checkpoint else load_checkpoint
    model, card = loader(args.model)
    threshold = ThresholdModel(args.threshold_db)

    scene = calibrate(args.grd, cfg)
    prob = water_probability(model, card.scaling, scene.db, tile=cfg.tile, pad=cfg.pad)
    ok = np.isfinite(scene.db)
    unet = (prob > card.cut_off) & ok
    thr = threshold.predict(scene.db) & ok
    n = int(ok.sum())
    summary = {
        "calibration": report.to_dict(),
        "mapped": True,
        "output": args.out,
        "spacing_m": list(scene.spacing_m),
        "looks": scene.looks,
        "incidence_deg": [float(scene.incidence_deg[0]), float(scene.incidence_deg[-1])],
        "median_sigma0_db": float(np.nanmedian(scene.db[::7, ::7])),
        "water_frac_unet": int(unet.sum()) / max(n, 1),
        "water_frac_threshold": int(thr.sum()) / max(n, 1),
        "agreement_iou": int((unet & thr).sum()) / max(int((unet | thr).sum()), 1),
    }
    write_water_map(
        args.out,
        args.grd,
        scene,
        prob,
        thr,
        tags={
            "floodintel_version": __version__,
            "unet_cut_off": str(card.cut_off),
            "threshold_db": str(threshold.db),
            "summary": json.dumps(summary, default=float),
        },
    )
    _emit(summary, args.out_json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="floodintel", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"floodintel {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    def data_dir(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data-dir", default="data/sen1floods11")

    def out(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out", help="also write the JSON result to this file")

    d = sub.add_parser("data", help="datasets").add_subparsers(dest="data_cmd", required=True)
    dl = d.add_parser("download", help="download Sen1Floods11 hand-labelled chips (~677 MB)")
    data_dir(dl)
    dl.add_argument("--max-chips", type=int, help="first N chips per split only")
    dl.set_defaults(func=cmd_data_download)

    b = sub.add_parser("baseline", help="tune the VV threshold on train, score on test")
    data_dir(b)
    out(b)
    b.set_defaults(func=cmd_baseline)

    t = sub.add_parser("train", help="train the VV U-Net")
    t.add_argument("--config", help="TOML file with TrainConfig fields")
    t.add_argument("--data-dir")
    t.add_argument("--model", help="checkpoint path to write")
    t.add_argument("--epochs", type=int)
    t.add_argument("--max-chips", type=int)
    t.add_argument("--seed", type=int)
    out(t)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="U-Net vs threshold on a split (default: test)")
    data_dir(e)
    e.add_argument("--model", required=True)
    e.add_argument("--notebook-checkpoint", action="store_true", help="file from notebook 02")
    e.add_argument("--threshold-db", type=float, help="skip tuning and use this threshold")
    e.add_argument("--split", default="test", choices=["train", "valid", "test"])
    e.add_argument("--max-chips", type=int)
    out(e)
    e.set_defaults(func=cmd_evaluate)

    i = sub.add_parser("iceye", help="ICEYE GRD scenes").add_subparsers(
        dest="iceye_cmd", required=True
    )
    ic = i.add_parser("check", help="calibration gates on pixel samples (exit 3 if any fails)")
    ic.add_argument("grd", nargs="+", help="GRD GeoTIFF path or URL (/vsicurl/https://...)")
    ic.add_argument("--config", help="TOML file with IceyeConfig fields")
    out(ic)
    ic.set_defaults(func=cmd_iceye_check)

    im = i.add_parser("map", help="calibrate a GRD and write a water-map GeoTIFF")
    im.add_argument("grd")
    im.add_argument("--model", required=True)
    im.add_argument("--notebook-checkpoint", action="store_true")
    im.add_argument("--out", required=True, help="output GeoTIFF")
    im.add_argument("--out-json", help="also write the summary JSON here")
    im.add_argument("--threshold-db", type=float, default=-16.75)
    im.add_argument("--config", help="TOML file with IceyeConfig fields")
    im.add_argument("--force", action="store_true", help="map even if a calibration gate fails")
    im.set_defaults(func=cmd_iceye_map)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        code: int = args.func(args)
    except (ValueError, FileNotFoundError) as e:
        log.error("%s", e)
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
