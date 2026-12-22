"""Command-line interface: `floodintel <command>`.

    floodintel data download            fetch Sen1Floods11 chips
    floodintel baseline                 tune the VV threshold on train, score it on test
    floodintel train [--config F]       train the U-Net (≈47 min on 4 CPU cores)
    floodintel evaluate --model F       U-Net vs threshold on the test split
    floodintel iceye check GRD...       calibration gates, no full read
    floodintel iceye map GRD --model F  calibrate, run both methods, write a GeoTIFF
    floodintel iceye discover --date D  open-data scenes acquired on a day
    floodintel iceye download ITEM      fetch a scene's GRD
    floodintel registry list            model versions and aliases
    floodintel model check --model F    smoke test: contract and behaviour, no dataset
    floodintel registry promote         challenger -> champion if it passes the model check
                                        and is clearly better

--model accepts a checkpoint path or an MLflow URI such as models:/floodintel-unet-vv@champion.
Tracking uses MLFLOW_TRACKING_URI (default sqlite:///mlruns.db in the working directory).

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


def _load_model(model: str, notebook_checkpoint: bool = False) -> Any:
    from floodintel.model import load_checkpoint, load_notebook_checkpoint

    path: str | Path = model
    if model.startswith(("models:/", "runs:/")):
        from floodintel.tracking import resolve_checkpoint

        path = resolve_checkpoint(model)
    return (load_notebook_checkpoint if notebook_checkpoint else load_checkpoint)(path)


def _pinned(model: str) -> str:
    """The registry version a `models:/name@alias` URI points to now; paths unchanged."""
    if not model.startswith("models:/"):
        return model
    from floodintel.tracking import pin_model_uri

    return pin_model_uri(model)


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
    run_id, version = None, None
    if args.track or args.register:
        from floodintel import tracking

        fp = sen1floods11.fingerprint(cfg.data_dir, data.chips)
        with tracking.TrainRun(cfg, fp, experiment=args.experiment) as run:
            res = train(cfg, data, on_epoch=run.log_epoch)
            run.finish(res)
        run_id = run.run_id
        if args.register:
            version = tracking.register(run_id)
    else:
        res = train(cfg, data)
    _emit(
        {
            "model_path": cfg.model_path,
            "mlflow_run_id": run_id,
            "model_version": version,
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

    resolved = _pinned(args.model)
    model, card = _load_model(resolved, args.notebook_checkpoint)
    threshold = _threshold_from(args, args.data_dir)
    data = sen1floods11.load(args.data_dir, (args.split,), args.max_chips)
    result = evaluate(model, card, threshold, data, split=args.split).to_dict()
    result["model"], result["model_resolved"] = args.model, resolved
    if args.track:
        from floodintel.tracking import log_evaluation

        result["mlflow_run_id"] = log_evaluation(args.model, result, resolved)
    _emit(result, args.out)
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
    from floodintel.threshold import ThresholdModel

    cfg = load_config(IceyeConfig, args.config)
    resolved = _pinned(args.model)
    if args.skip_existing and Path(args.out).exists():
        previous = _existing_map_summary(args.out, resolved, cfg.tile, cfg.pad)
        if previous is not None:
            log.info(
                "%s exists, made with %s (tile %d, pad %d): not mapped again",
                args.out,
                resolved,
                cfg.tile,
                cfg.pad,
            )
            _emit({**previous, "reused": True}, args.out_json)
            return 0
    report = check_calibration(args.grd, cfg)
    if not report.passed and not args.force:
        log.error("calibration gate failed: %s (use --force to map anyway)", report.reasons)
        _emit({"calibration": report.to_dict(), "mapped": False}, args.out_json)
        return EXIT_GATE_FAILED
    model, card = _load_model(resolved, args.notebook_checkpoint)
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
        "model": args.model,
        "model_resolved": resolved,
        "tile": cfg.tile,
        "pad": cfg.pad,
        "spacing_m": list(scene.spacing_m),
        "looks": scene.looks,
        "incidence_deg": [float(scene.incidence_deg[0]), float(scene.incidence_deg[-1])],
        "median_sigma0_db": float(np.nanmedian(scene.db[::7, ::7])),
        "water_frac_unet": int(unet.sum()) / max(n, 1),
        "water_frac_threshold": int(thr.sum()) / max(n, 1),
        "agreement_iou": int((unet & thr).sum()) / max(int((unet | thr).sum()), 1),
        "reused": False,
    }
    write_water_map(
        args.out,
        args.grd,
        scene,
        prob,
        thr,
        tags={
            "floodintel_version": __version__,
            "model": args.model,
            "model_resolved": resolved,
            "unet_cut_off": str(card.cut_off),
            "threshold_db": str(threshold.db),
            "summary": json.dumps(summary, default=float),
        },
    )
    _emit(summary, args.out_json)
    return 0


def _existing_map_summary(path: str, resolved: str, tile: int, pad: int) -> dict[str, Any] | None:
    """The summary stored in a finished map, if it was made with the same model version and
    tiling (maps from before v0.1.0 record no tiling and are made again)."""
    import rasterio

    with rasterio.open(path) as src:
        tags = src.tags()
    if tags.get("model_resolved") != resolved or "summary" not in tags:
        return None
    summary: dict[str, Any] = json.loads(tags["summary"])
    if (summary.get("tile"), summary.get("pad")) != (tile, pad):
        return None
    return summary


def cmd_iceye_discover(args: argparse.Namespace) -> int:
    from datetime import date

    from floodintel.iceye_catalog import discover

    day = date.fromisoformat(args.date)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    scenes = [s.to_dict() for s in discover(day, modes, args.catalog)]
    _emit({"date": day.isoformat(), "modes": list(modes), "scenes": scenes}, args.out)
    return 0


def cmd_iceye_download(args: argparse.Namespace) -> int:
    from floodintel.iceye_catalog import download_grd

    _emit(download_grd(args.item_url, args.dir).to_dict(), args.out)
    return 0


def cmd_registry_resolve(args: argparse.Namespace) -> int:
    _emit({"model": args.model, "model_resolved": _pinned(args.model)}, args.out)
    return 0


def cmd_model_check(args: argparse.Namespace) -> int:
    from floodintel.config import IceyeConfig, load_config
    from floodintel.modelcheck import check_model

    cfg = load_config(IceyeConfig, args.config)
    resolved = _pinned(args.model)
    model, card = _load_model(resolved, args.notebook_checkpoint)
    report = check_model(model, card, tile=cfg.tile, pad=cfg.pad, behaviour=not args.contract_only)
    _emit({"model": args.model, "model_resolved": resolved, **report.to_dict()}, args.out)
    return 0 if report.passed else EXIT_GATE_FAILED


def cmd_registry_list(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from floodintel.tracking import list_versions

    _emit([asdict(v) for v in list_versions(args.name)], None)
    return 0


def cmd_registry_promote(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from floodintel import sen1floods11, tracking
    from floodintel.evaluate import compare_models
    from floodintel.promotion import decide

    challenger = tracking.alias_version(args.name, tracking.CHALLENGER)
    if challenger is None:
        raise ValueError(
            f"{args.name} has no '{tracking.CHALLENGER}' alias; register a model first"
        )
    champion = tracking.alias_version(args.name, tracking.CHAMPION)
    model_check = "skipped"
    failed: tuple[str, ...] = ()
    if not args.no_model_check:
        from floodintel.config import IceyeConfig
        from floodintel.modelcheck import check_model

        cfg = IceyeConfig()
        model, card = _load_model(f"models:/{args.name}/{challenger}")
        report = check_model(model, card, tile=cfg.tile, pad=cfg.pad)
        model_check, failed = ("passed" if report.passed else "failed"), tuple(report.failed)
    comparison = None
    if model_check != "failed" and champion is not None and champion != challenger:
        data = sen1floods11.load(args.data_dir, (args.split,), args.max_chips)
        comparison = compare_models(
            _load_model(f"models:/{args.name}/{challenger}"),
            _load_model(f"models:/{args.name}/{champion}"),
            data,
            split=args.split,
        )
    decision = decide(
        challenger,
        champion,
        comparison,
        args.split,
        args.min_gain,
        args.dry_run,
        model_check=model_check,
        failed_checks=failed,
    )
    run_id = tracking.apply_promotion(decision, args.name)
    _emit({**asdict(decision), "mlflow_run_id": run_id}, args.out)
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
    t.add_argument("--track", action="store_true", help="log the run to MLflow")
    t.add_argument("--register", action="store_true", help="track, then register as challenger")
    t.add_argument("--experiment", default="unet-vv-train", help="MLflow experiment name")
    out(t)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="U-Net vs threshold on a split (default: test)")
    data_dir(e)
    e.add_argument("--model", required=True)
    e.add_argument("--notebook-checkpoint", action="store_true", help="file from notebook 02")
    e.add_argument("--threshold-db", type=float, help="skip tuning and use this threshold")
    e.add_argument("--split", default="test", choices=["train", "valid", "test"])
    e.add_argument("--max-chips", type=int)
    e.add_argument("--track", action="store_true", help="log the evaluation to MLflow")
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
    im.add_argument(
        "--skip-existing",
        action="store_true",
        help="if --out exists and was made with the same model version, reuse it",
    )
    im.set_defaults(func=cmd_iceye_map)

    from floodintel.iceye_catalog import CATALOG, DEFAULT_MODES

    idc = i.add_parser("discover", help="open-data scenes acquired on a day (UTC)")
    idc.add_argument("--date", required=True, help="YYYY-MM-DD")
    idc.add_argument("--modes", default=",".join(DEFAULT_MODES), help="comma-separated")
    idc.add_argument("--catalog", default=CATALOG)
    out(idc)
    idc.set_defaults(func=cmd_iceye_discover)

    idl = i.add_parser("download", help="fetch a scene's GRD (skipped if already complete)")
    idl.add_argument("item_url", help="STAC item URL, as `discover` lists it")
    idl.add_argument("--dir", default="data/iceye")
    out(idl)
    idl.set_defaults(func=cmd_iceye_download)

    mc = sub.add_parser("model", help="model checks").add_subparsers(
        dest="model_cmd", required=True
    )
    mk = mc.add_parser(
        "check", help="smoke test: contract and behaviour, no dataset (exit 3 if any fails)"
    )
    mk.add_argument("--model", required=True)
    mk.add_argument("--notebook-checkpoint", action="store_true")
    mk.add_argument("--contract-only", action="store_true", help="skip the behaviour checks")
    mk.add_argument("--config", help="TOML file with IceyeConfig fields (tile, pad)")
    out(mk)
    mk.set_defaults(func=cmd_model_check)

    r = sub.add_parser("registry", help="MLflow model registry").add_subparsers(
        dest="registry_cmd", required=True
    )
    rl = r.add_parser("list", help="versions, aliases and tags")
    rl.add_argument("--name", default="floodintel-unet-vv")
    rl.set_defaults(func=cmd_registry_list)

    rr = r.add_parser("resolve", help="the version a models:/name@alias URI points to now")
    rr.add_argument("model")
    out(rr)
    rr.set_defaults(func=cmd_registry_resolve)

    rp = r.add_parser(
        "promote",
        help="make the challenger champion if its IoU gain's 95%% interval is above --min-gain",
    )
    rp.add_argument("--name", default="floodintel-unet-vv")
    data_dir(rp)
    rp.add_argument("--split", default="test", choices=["valid", "test"])
    rp.add_argument("--min-gain", type=float, default=0.0)
    rp.add_argument("--max-chips", type=int)
    rp.add_argument("--dry-run", action="store_true", help="decide and log, move no aliases")
    rp.add_argument(
        "--no-model-check",
        action="store_true",
        help="skip the challenger's model smoke test (recorded in the decision)",
    )
    out(rp)
    rp.set_defaults(func=cmd_registry_promote)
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
