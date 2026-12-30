"""Command-line interface: `floodintel <command>`.

    floodintel data download            fetch Sen1Floods11 chips
    floodintel data iceye-chips         cut labelled training chips from ICEYE open data
    floodintel baseline                 tune the VV threshold on train, score it on test
    floodintel train [--config F]       train the U-Net (≈47 min on 4 CPU cores)
    floodintel train-joint              train on Sen1Floods11 and ICEYE chips together
    floodintel evaluate-iceye --model F accuracy on the ICEYE test chips
    floodintel evaluate --model F       U-Net vs threshold on the test split
    floodintel iceye check GRD...       calibration gates, no full read
    floodintel iceye map GRD --model F  calibrate, run both methods, write a GeoTIFF
    floodintel iceye discover --date D  open-data scenes acquired on a day
    floodintel iceye download ITEM      fetch a scene's GRD
    floodintel registry list            model versions and aliases
    floodintel model check --model F    smoke test: contract and behaviour, no dataset
    floodintel cloud publish-model M    copy a model, with its registry version, to s3:// or a dir
    floodintel cloud map --from --to    map a date range's scenes in parallel on Dask
    floodintel accuracy MAP...          score water maps against public maps of permanent water
    floodintel registry promote         challenger -> champion if it passes the model check
                                        and is clearly better
    floodintel registry import FILE     a checkpoint trained elsewhere -> challenger
    floodintel registry rollback        champion -> the version it replaced (or --to N)
    floodintel monitor profile LOC...   reference profile from map summaries (dirs, s3://, files)
    floodintel monitor check LOC...     new summaries or run reports against a profile;
                                        exit 4 on alerts
    floodintel status publish RUN       the public status page (status.json, map thumbnails,
                                        widget) for a cloud run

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

from floodintel import __version__

log = logging.getLogger("floodintel")

EXIT_GATE_FAILED = 3
EXIT_ALERTS = 4  # monitor check found alerts
EXIT_NO_PROFILE = 5  # monitor check: the profile does not exist (nothing to compare with yet)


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


def cmd_data_iceye_chips(args: argparse.Namespace) -> int:
    from floodintel import iceye_chips, sen1floods11

    splits = args.split or sen1floods11.SPLITS
    n = iceye_chips.download(args.iceye_dir, splits, max_per_scene=args.max_chips)
    _emit({"iceye_dir": args.iceye_dir, "chips": n}, None)
    return 0


def cmd_train_joint(args: argparse.Namespace) -> int:
    from floodintel import iceye_chips, sen1floods11
    from floodintel.config import JointTrainConfig, load_config
    from floodintel.train_joint import train_joint

    cfg = load_config(
        JointTrainConfig,
        args.config,
        data_dir=args.data_dir,
        iceye_dir=args.iceye_dir,
        model_path=args.model,
        epochs=args.epochs,
        seed=args.seed,
    )
    data = sen1floods11.load(cfg.data_dir, ("train", "valid"), cfg.max_chips)
    chips = iceye_chips.load(cfg.iceye_dir, ("train", "valid"), cfg.max_chips)
    res = train_joint(cfg, data, chips)
    _emit(
        {
            "model_path": cfg.model_path,
            "cut_off": res.card.cut_off,
            "valid": res.valid,
            "cut_sweep": res.cut_sweep,
            "minutes": res.minutes,
            "history": res.history,
        },
        args.out,
    )
    return 0


def cmd_evaluate_iceye(args: argparse.Namespace) -> int:
    from floodintel import iceye_chips
    from floodintel.train_joint import evaluate_iceye

    resolved = _pinned(args.model)
    model, card = _load_model(resolved)
    chips = iceye_chips.load(args.iceye_dir, (args.split,))
    result = evaluate_iceye(model, card, chips)
    head = {"model": args.model, "model_resolved": resolved, "split": args.split}
    _emit({**head, **result}, args.out)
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
    from floodintel.mapping import existing_map_summary, map_scene

    cfg = load_config(IceyeConfig, args.config)
    resolved = _pinned(args.model)
    if args.skip_existing and Path(args.out).exists():
        previous = existing_map_summary(args.out, resolved, cfg)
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
    summary = map_scene(
        args.grd,
        lambda: _load_model(resolved, args.notebook_checkpoint),
        cfg,
        args.out,
        model_label=args.model,
        model_resolved=resolved,
        threshold_db=args.threshold_db,
        force=args.force,
    )
    _emit(summary, args.out_json)
    if not summary["mapped"]:
        log.error("use --force to map anyway")
        return EXIT_GATE_FAILED
    return 0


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


def cmd_cloud_publish_model(args: argparse.Namespace) -> int:
    from floodintel.cloud import publish_model

    if args.name and args.model.startswith(("models:/", "runs:/")):
        raise ValueError("--name is for a checkpoint file; a registry version has its own")
    resolved = _pinned(args.model)
    src: str | Path = resolved
    registry: dict[str, Any] = {}
    if resolved.startswith(("models:/", "runs:/")):
        from floodintel.tracking import list_versions, resolve_checkpoint

        src = resolve_checkpoint(resolved)
        if resolved.startswith("models:/"):
            name, _, number = resolved.removeprefix("models:/").rpartition("/")
            for v in list_versions(name):
                if v.version == number:
                    registry = {"tags": v.tags, "aliases": v.aliases}
    if args.name:
        resolved = args.name
    meta = publish_model(str(src), args.to, resolved, args.model, registry)
    _emit({"to": args.to, **meta}, args.out)
    return 0


def cmd_cloud_map(args: argparse.Namespace) -> int:
    from datetime import date

    from floodintel.cloud import Job, local_cluster, run
    from floodintel.config import IceyeConfig, load_config
    from floodintel.iceye_catalog import discover_range

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    refs = discover_range(date.fromisoformat(args.start), date.fromisoformat(args.end), modes)
    scenes = [r.to_dict() for r in refs][: args.limit or None]
    log.info("%d scenes from %s to %s (%s)", len(scenes), args.start, args.end, ",".join(modes))
    job = Job(
        model=args.model,
        out=args.out_prefix,
        cfg=load_config(IceyeConfig, args.config),
        threshold_db=args.threshold_db,
        torch_threads=args.threads,
        work_dir=args.work_dir,
        accuracy=not args.no_accuracy,
    )
    from contextlib import nullcontext

    from distributed import Client

    # close the client, then the cluster: the other order logs connection errors at exit
    cluster = (
        nullcontext(args.scheduler)
        if args.scheduler
        else local_cluster(args.workers, args.memory_limit)
    )
    with cluster as c, Client(c) as client:
        report = run(scenes, job, client, run_id=args.run_id, retries=args.retries)
    result = {k: v for k, v in report.to_dict().items() if k != "rows"}
    alerts = 0
    if args.profile:
        result["monitoring"] = _monitor_run(report.rows, args, report.run_id)
        alerts = result["monitoring"].get("counts", {}).get("alert", 0)
    if args.status:
        result["status"] = _publish_status(args.out_prefix, report.run_id, args.status)
    _emit(result, args.out)
    if report.counts()["failed"]:
        return 1
    return EXIT_ALERTS if alerts else 0


def _monitor_run(
    rows: list[dict[str, Any]], args: argparse.Namespace, run_id: str
) -> dict[str, Any]:
    """Check a cloud run's summaries against --profile; the report goes next to the run's."""
    import os

    from floodintel import monitoring, storage

    if not storage.exists(args.profile):
        log.warning("no profile at %s: run not checked", args.profile)
        return {"profile": args.profile, "skipped": "no profile"}
    profile = monitoring.Profile.from_dict(json.loads(storage.read_text(args.profile)))
    summaries = [r for r in rows if "calibration" in r]
    if not summaries:
        return {"profile": profile.name, "skipped": "no summaries"}
    report = monitoring.check(summaries, profile)
    uri = storage.join(args.out_prefix, "runs", run_id, "monitoring.json")
    storage.write_text(uri, json.dumps(report.to_dict(), indent=2) + "\n")
    for f in report.findings:
        log.log(logging.WARNING if f.severity != "info" else logging.INFO,
                "[%s] %s %s", f.severity, f.check, f.message)  # fmt: skip
    url = os.environ.get("FLOODINTEL_ALERT_WEBHOOK")
    if report.alerts and url:
        try:
            _notify(url, monitoring.message(report))
        except OSError as e:
            log.error("could not send the alert to the webhook: %s", e)
    return {"report": uri, "profile": profile.name, "counts": report.to_dict()["counts"]}


def _publish_status(out_prefix: str, run_id: str, to: str) -> dict[str, Any]:
    """The status page for a finished run. A failure here is logged, and the run's result
    (its maps and report are written by now) stays what it was."""
    from floodintel import status, storage

    try:
        return status.publish(storage.join(out_prefix, "runs", run_id), to)
    except Exception as e:
        log.error("could not publish the status page to %s: %s", to, e)
        return {"to": to, "error": str(e)}


def cmd_accuracy(args: argparse.Namespace) -> int:
    import tempfile

    from floodintel import accuracy, storage

    scenes: dict[str, Any] = {}
    for uri in args.maps:
        with tempfile.TemporaryDirectory(prefix="floodintel-accuracy-") as tmp:
            remote = storage.is_remote(uri)
            tif = storage.download(uri, Path(tmp, "map.tif")) if remote else Path(uri)
            scenes[uri] = accuracy.score_map(tif)
        log.info("%s: scored", uri)
    _emit({"scenes": scenes, "pooled": accuracy.pool(scenes.values())}, args.out)
    return 0


def cmd_status_publish(args: argparse.Namespace) -> int:
    from floodintel import status

    run_dir = args.run.removesuffix("/report.json").rstrip("/")
    _emit(
        status.publish(run_dir, args.to, thumbs=args.thumbnails, pictures=args.pictures), args.out
    )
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


def _gate_scenes(args: argparse.Namespace) -> Any:
    """ICEYE chips for the promotion gate. Missing chips stop it: deciding on Sentinel-1 alone
    would quietly be the old rule (ADR 0017)."""
    from floodintel import iceye_chips

    try:
        return iceye_chips.load(args.iceye_dir, (args.split,), args.max_chips)
    except FileNotFoundError as e:
        raise ValueError(
            f"one of the models was trained on ICEYE scenes, so the gate needs ICEYE chips "
            f"({e.filename} is missing): run `floodintel data iceye-chips --split {args.split}` "
            "or set --iceye-dir"
        ) from e


def cmd_registry_import(args: argparse.Namespace) -> int:
    from floodintel import tracking

    _emit(tracking.import_checkpoint(args.checkpoint, args.note, args.name), args.out)
    return 0


def cmd_registry_promote(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from floodintel import sen1floods11, tracking
    from floodintel.evaluate import compare_models, compare_models_iceye
    from floodintel.modelcheck import trained_on_iceye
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
    comparison = iceye = None
    if model_check != "failed" and champion is not None and champion != challenger:
        new = _load_model(f"models:/{args.name}/{challenger}")
        old = _load_model(f"models:/{args.name}/{champion}")
        if trained_on_iceye(new[1]) or trained_on_iceye(old[1]):
            scenes = _gate_scenes(args)
            iceye = compare_models_iceye(new, old, scenes)
        data = sen1floods11.load(args.data_dir, (args.split,), args.max_chips)
        comparison = compare_models(new, old, data, split=args.split)
    decision = decide(
        challenger,
        champion,
        comparison,
        args.split,
        args.min_gain,
        args.dry_run,
        model_check=model_check,
        failed_checks=failed,
        iceye=iceye,
        max_flood_loss=args.max_flood_loss,
        override_reason=args.override,
    )
    run_id = tracking.apply_promotion(decision, args.name)
    _emit({**asdict(decision), "mlflow_run_id": run_id}, args.out)
    return 0


def cmd_registry_rollback(args: argparse.Namespace) -> int:
    from floodintel import tracking

    _emit(tracking.rollback(args.reason, args.to, args.name), args.out)
    return 0


def cmd_monitor_profile(args: argparse.Namespace) -> int:
    from floodintel import monitoring, storage

    paths = monitoring.summary_paths(args.summaries)
    profile = monitoring.build_profile(monitoring.load_summaries(paths), args.name)
    storage.write_text(args.out, json.dumps(profile.to_dict(), indent=2) + "\n")
    d = profile.to_dict()
    _emit({k: d[k] for k in ("name", "model_resolved", "scenes", "mapped", "gate_pass_rate",
                             "processors")} | {"out": str(args.out)}, None)  # fmt: skip
    return 0


def _notify(url: str, text: str) -> None:
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as r:  # the operator's URL
        log.info("alert sent to the webhook: HTTP %s", r.status)


def cmd_monitor_check(args: argparse.Namespace) -> int:
    import os

    from floodintel import monitoring, storage

    if not storage.exists(args.profile):
        log.warning("no profile at %s: build one with `floodintel monitor profile`", args.profile)
        return EXIT_NO_PROFILE
    profile = monitoring.Profile.from_dict(json.loads(storage.read_text(args.profile)))
    paths = monitoring.summary_paths(args.summaries)
    if not paths:  # a wrong path, most likely; a report of a day without scenes is fine
        raise ValueError(f"no map summaries in {' '.join(args.summaries)}")
    summaries = monitoring.load_summaries(paths)
    report = monitoring.check(summaries, profile)
    _emit(report.to_dict(), args.out)
    for f in report.findings:
        log.log(logging.WARNING if f.severity != "info" else logging.INFO,
                "[%s] %s %s", f.severity, f.check, f.message)  # fmt: skip
    url = args.webhook or os.environ.get("FLOODINTEL_ALERT_WEBHOOK")
    if report.alerts and url:
        try:
            _notify(url, monitoring.message(report))
        except OSError as e:  # the report and the exit code still say it
            log.error("could not send the alert to the webhook: %s", e)
    return EXIT_ALERTS if report.alerts else 0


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

    di = d.add_parser("iceye-chips", help="cut labelled ICEYE chips out of the open data")
    di.add_argument("--iceye-dir", default="data/iceye_chips")
    di.add_argument(
        "--split",
        action="append",
        choices=["train", "valid", "test"],
        help="only this split (repeatable; default: all). The promotion gate needs test",
    )
    di.add_argument("--max-chips", type=int, help="first N chips per scene only")
    di.set_defaults(func=cmd_data_iceye_chips)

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

    tj = sub.add_parser("train-joint", help="train on Sen1Floods11 and ICEYE chips together")
    tj.add_argument("--config", help="TOML file with JointTrainConfig fields")
    tj.add_argument("--data-dir")
    tj.add_argument("--iceye-dir")
    tj.add_argument("--model", help="checkpoint path to write")
    tj.add_argument("--epochs", type=int)
    tj.add_argument("--seed", type=int)
    out(tj)
    tj.set_defaults(func=cmd_train_joint)

    ei = sub.add_parser("evaluate-iceye", help="permanent-water scores on ICEYE chips")
    ei.add_argument("--model", required=True)
    ei.add_argument("--iceye-dir", default="data/iceye_chips")
    ei.add_argument("--split", default="test", choices=["train", "valid", "test"])
    out(ei)
    ei.set_defaults(func=cmd_evaluate_iceye)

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

    from floodintel.promotion import MAX_FLOOD_LOSS

    ri = r.add_parser("import", help="register a checkpoint trained elsewhere, as challenger")
    ri.add_argument("checkpoint")
    ri.add_argument("--note", required=True, help="where it comes from; recorded on the version")
    ri.add_argument("--name", default="floodintel-unet-vv")
    out(ri)
    ri.set_defaults(func=cmd_registry_import)

    rp = r.add_parser(
        "promote",
        help="make the challenger champion if its IoU gain's 95%% interval is above --min-gain",
    )
    rp.add_argument("--name", default="floodintel-unet-vv")
    data_dir(rp)
    rp.add_argument("--split", default="test", choices=["valid", "test"])
    rp.add_argument("--min-gain", type=float, default=0.0)
    rp.add_argument(
        "--max-flood-loss",
        type=float,
        default=MAX_FLOOD_LOSS,
        help="with a model trained on ICEYE: the Sen1Floods11 IoU loss that must be ruled out",
    )
    rp.add_argument("--iceye-dir", default="data/iceye_chips")
    rp.add_argument(
        "--override",
        metavar="REASON",
        help="promote even if the comparison says no; recorded. Not past a failed model check",
    )
    rp.add_argument("--max-chips", type=int)
    rp.add_argument("--dry-run", action="store_true", help="decide and log, move no aliases")
    rp.add_argument(
        "--no-model-check",
        action="store_true",
        help="skip the challenger's model smoke test (recorded in the decision)",
    )
    out(rp)
    rp.set_defaults(func=cmd_registry_promote)

    rb = r.add_parser("rollback", help="champion -> the version it replaced, or --to N")
    rb.add_argument("--name", default="floodintel-unet-vv")
    rb.add_argument("--to", help="version to make champion (default: the one replaced)")
    rb.add_argument("--reason", required=True, help="why; recorded on the version and the run")
    out(rb)
    rb.set_defaults(func=cmd_registry_rollback)

    mo = sub.add_parser(
        "monitor", help="inputs and predictions against a reference"
    ).add_subparsers(dest="monitor_cmd", required=True)
    mp = mo.add_parser("profile", help="reference profile from map summaries")
    mp.add_argument("summaries", nargs="+", help="summary files, directories or s3:// prefixes")
    mp.add_argument("--name", required=True, help="e.g. the period or run it describes")
    mp.add_argument("--out", required=True, help="profile JSON (local or s3://)")
    mp.set_defaults(func=cmd_monitor_profile)

    mk = mo.add_parser(
        "check", help="new summaries against a profile; exit 4 on alerts, 5 without a profile"
    )
    mk.add_argument("summaries", nargs="+", help="summary files, directories or s3:// prefixes")
    mk.add_argument("--profile", required=True)
    mk.add_argument("--webhook", help="POST alerts here (default: $FLOODINTEL_ALERT_WEBHOOK)")
    out(mk)
    mk.set_defaults(func=cmd_monitor_check)

    st = sub.add_parser("status", help="the public status page").add_subparsers(
        dest="status_cmd", required=True
    )
    sp = st.add_parser("publish", help="status.json, map thumbnails and the widget for a run")
    sp.add_argument("run", help="a run's directory, <out>/runs/<id> (local or s3://)")
    sp.add_argument("--to", required=True, help="where the page goes, e.g. s3://<public bucket>")
    sp.add_argument("--thumbnails", type=int, default=6, help="newest mapped scenes to show")
    sp.add_argument("--pictures", type=int, default=3,
                    help="how many of those get a radar and a water picture")  # fmt: skip
    out(sp)
    sp.set_defaults(func=cmd_status_publish)

    ac = sub.add_parser(
        "accuracy", help="score water maps against public maps of permanent water (downloads them)"
    )
    ac.add_argument("maps", nargs="+", help="water-map GeoTIFFs (local or s3://)")
    out(ac)
    ac.set_defaults(func=cmd_accuracy)

    c = sub.add_parser("cloud", help="many scenes on Dask; s3:// or local storage").add_subparsers(
        dest="cloud_cmd", required=True
    )
    cp = c.add_parser("publish-model", help="copy a model to a directory with its version")
    cp.add_argument("model", help="checkpoint path or models:/ URI (an alias is pinned)")
    cp.add_argument("--to", required=True, help="directory, e.g. s3://bucket/models/<name>/<n>")
    cp.add_argument("--name", help="for a checkpoint file: what its maps and reports call it "
                    "(default: the file's path)")  # fmt: skip
    out(cp)
    cp.set_defaults(func=cmd_cloud_publish_model)

    cm = c.add_parser("map", help="map the scenes acquired in a date range, in parallel")
    cm.add_argument("--from", dest="start", required=True, help="first day, YYYY-MM-DD")
    cm.add_argument("--to", dest="end", required=True, help="last day (inclusive)")
    cm.add_argument("--modes", default="SC,SCW")
    cm.add_argument("--model", required=True, help="directory written by publish-model")
    cm.add_argument("--out-prefix", required=True, help="where maps/ and runs/ go")
    cm.add_argument("--workers", type=int, default=1, help="local worker processes")
    cm.add_argument("--threads", type=int, default=4, help="torch threads per scene")
    cm.add_argument("--memory-limit", default="auto", help="per worker, e.g. 16GiB")
    cm.add_argument("--scheduler", help="address of a running Dask scheduler instead")
    cm.add_argument("--work-dir", default="", help="worker scratch directory")
    cm.add_argument("--retries", type=int, default=2)
    cm.add_argument("--limit", type=int, help="only the first N scenes (tests, demos)")
    cm.add_argument("--run-id", help="default: the start time, UTC")
    cm.add_argument("--threshold-db", type=float, default=-16.75)
    cm.add_argument(
        "--status", help="also publish the status page here (e.g. s3://<public bucket>)"
    )
    cm.add_argument(
        "--no-accuracy",
        action="store_true",
        help="do not score the maps against public maps of permanent water",
    )
    cm.add_argument("--config", help="TOML file with IceyeConfig fields")
    cm.add_argument(
        "--profile",
        help="monitoring profile: check the run's scenes, write runs/<id>/monitoring.json, "
        "exit 4 on alerts ($FLOODINTEL_ALERT_WEBHOOK gets them)",
    )
    out(cm)
    cm.set_defaults(func=cmd_cloud_map)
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
