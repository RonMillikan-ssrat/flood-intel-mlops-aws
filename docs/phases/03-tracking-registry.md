# Phase 3: Tracking and registry

**Goal:** every training run is recorded with what produced it, every model that might be used
is a numbered version in a registry, and "which model is production" is an alias that only
moves when a challenger is measurably better. Decisions: [ADR 0005](../adr/0005-mlflow-tracking-and-registry.md).

## What was added

| File | Purpose |
|---|---|
| `src/floodintel/tracking.py` | MLflow runs (`TrainRun`), evaluation runs, registry (`register`, `list_versions`, aliases), `resolve_checkpoint` for `models:/` and `runs:/` URIs |
| `src/floodintel/promotion.py` | The promotion rule as a pure function (`decide`), testable without MLflow |
| `src/floodintel/evaluate.py` | `compare_models`: two U-Nets on the same chips, paired bootstrap |
| `src/floodintel/sen1floods11.py` | `fingerprint`: sha256 over every chip file and the split assignment |
| `src/floodintel/cli.py` | `train --track/--register`, `evaluate --track`, `registry list`, `registry promote [--dry-run] [--min-gain]`; `--model` accepts registry URIs |
| `tests/test_tracking.py` | 15 tests against a throwaway SQLite store per test |
| `Makefile` | `make mlflow-ui` |

## What a training run records

| Kind | Content |
|---|---|
| Params | all 13 `TrainConfig` fields |
| Metrics | `train_loss`, `valid_iou` per epoch; `best_valid_iou`, `best_epoch`, `cut_off`, `minutes` |
| Tags | `git.commit`, `git.dirty`, `data.sen1floods11` (sha256), `floodintel.version`, `torch.version`, `torch.threads` |
| Artifacts | `model/checkpoint.pt` + `model/card.json` (what the registry points to), `history.json` |

## The registry flow

```text
floodintel train --register     ->  new version, alias "challenger"
floodintel registry promote     ->  no champion yet:  challenger becomes "champion"
                                    otherwise: compare both on the test split;
                                    move "champion" only if the 95% interval of the
                                    IoU gain is entirely above --min-gain (default 0)
                                    every decision is logged as a run (unet-vv-promotion)
```

## The run done in this phase

Two full training runs (40 epochs, all defaults), differing only in seed:

| | v1: seed 0 | v2: seed 1 |
|---|---|---|
| Best epoch / cut-off (chosen on valid) | 32 / 0.50 | 32 / 0.30 |
| Valid IoU | 0.5922 | 0.5843 |
| Test IoU | 0.5684 | 0.5644 |
| Promotion | first model: champion | gain -0.0040, 95% interval [-0.0191, +0.0088]: **rejected** |

- **Seed-to-seed spread** (not measurable in phase 1, which had one seed): 0.008 on valid,
  0.004 on test. The U-Net's gain over the threshold (+0.104 test IoU) is about 25× larger, so
  the phase 1 conclusion does not depend on the seed. Two seeds give a spread, not a
  distribution; more seeds would be needed to quote a standard deviation.
- **The gate did what it is for:** the challenger was slightly worse, within noise, and the
  champion stayed. A "higher number wins" rule would have kept it too in this case, but would
  have swapped champions on a +0.004 difference just as readily.
- **Tracking does not change training:** seed 0 with tracking produced weights bitwise equal to
  the untracked phase 2 run.
- The champion evaluated through `models:/floodintel-unet-vv@champion` gives test IoU 0.5684
  against 0.4641 for the threshold, the phase 1 and 2 numbers.
- All runs here are tagged `git.dirty = true`: phase 3's code was not yet committed when they
  ran. Training code was unchanged from the phase 2 commit they record (`18fb34c`).

## Caveats

- Models trained on ICEYE scenes are also compared on ICEYE scenes, and a checkpoint trained
  elsewhere can be imported: [ADR 0017](../adr/0017-promotion-gate-with-iceye.md).
- Promotion decisions use the test split. After many decisions, the current champion's test IoU
  is optimistic; each decision run records the numbers it was based on.
- `mlruns.db` and `mlruns/` are local and gitignored: the registry lives only on the machine
  that ran it until phase 4 adds a tracking server.
- One SQLAlchemy 2.1 deprecation warning from inside MLflow is ignored in the test settings.

## How to verify

```bash
make check                                   # 82 tests, includes test_tracking.py
uv run floodintel train --register           # ~47 min; tracked run + version, alias challenger
uv run floodintel registry promote           # first time: becomes champion
uv run floodintel registry list
uv run floodintel evaluate --model models:/floodintel-unet-vv@champion --track
make mlflow-ui                               # http://localhost:5000
```
