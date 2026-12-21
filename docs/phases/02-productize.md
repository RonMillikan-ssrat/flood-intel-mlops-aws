# Phase 2: Productize

**Goal:** turn the phase 1 notebooks into an installable, typed, tested package with a CLI,
without changing any result. The notebooks stay as they were (the record of what was run); the
package has to reproduce their numbers, and golden tests check that it does.

## Where the notebook code went

| Notebook code | Module | What changed on the way |
|---|---|---|
| `iou`, bootstrap over chips (01, 02) | `metrics.py` | Per-chip counts as a type; paired bootstrap as a function |
| dB clip and scaling (02, 03) | `scaling.py` | `DbScaling`, a frozen object saved inside every checkpoint |
| Threshold sweep (01) | `threshold.py` | Same grid and tie-breaking as notebook 01 |
| `UNet`, copied in 02 and 03 | `model.py` | One definition; same layout, so notebook weights load. Checkpoints carry a `ModelCard` and a format version |
| Tiled inference (03) | `inference.py` | Tiling separated from the model, so it is testable with a trivial function |
| Training loop (02) | `train.py` | Same order of random draws, so the same weights come out |
| Test-split comparison (02) | `evaluate.py` | Returns a typed `Evaluation` with per-region scores |
| Download and load (01) | `sen1floods11.py` | No pandas; `.part` files so an interrupted download is not mistaken for a complete one |
| ICEYE calibration (03) | `iceye.py` | Metadata as a typed object; scipy boxcar replaced by ~15 lines of numpy; calibration *gates*; GeoTIFF output |
| Parameters cells | `config.py` | Typed dataclasses from TOML; unknown keys and wrong types rejected |
| (none) | `cli.py` | `floodintel` command |

## CLI

| Command | Does | Output |
|---|---|---|
| `floodintel data download` | Fetch Sen1Floods11 (~677 MB, skips what exists) | chip count |
| `floodintel baseline` | Tune the VV threshold on train, score on test | JSON |
| `floodintel train [--config F]` | Train the U-Net; defaults = notebook 02 | checkpoint + JSON history |
| `floodintel evaluate --model F` | U-Net vs threshold on test, bootstrap interval, per region | JSON |
| `floodintel iceye check GRD...` | Calibration gates on pixel samples (works on `/vsicurl/` URLs, no download) | JSON; exit 3 if a gate fails |
| `floodintel iceye map GRD --model F --out O.tif` | Gate, calibrate, run both methods, write a 2-band GeoTIFF | GeoTIFF + JSON summary |

JSON goes to stdout and logs to stderr. Exit codes: 0 ok, 2 bad input or config, 3 calibration
gate failed.

## Calibration gates (from phase 1, notebook 03)

| Gate | Passes when | Catches |
|---|---|---|
| DN floor | 1st percentile / median of DN ≤ 0.5 (Rayleigh speckle: ~0.12) | The stripmap GRDs whose DN sits on a ~3,400 floor (ratio ~0.95) |
| Plausible σ⁰ | Median single-look σ⁰ of the sample in [-20, -3] dB | The Nepal scan scene (+1.2 dB) |

Both bounds are heuristics set from four scenes, configurable in `IceyeConfig`. They stop the
silent failure seen in phase 1 (a mis-calibrated scene maps to "no water" without an error);
they do not prove a scene is correctly calibrated.

## Tests

| Kind | Where | Examples |
|---|---|---|
| Unit | `test_metrics.py`, `test_scaling_threshold_config.py`, `test_model_inference.py`, `test_iceye.py` | IoU by hand; property tests (IoU bounded and symmetric); tiles cover every pixel exactly once; power-vs-amplitude averaging bias equals π/4 (-1.05 dB); boxcar equals `scipy.ndimage.uniform_filter` |
| Synthetic end-to-end | `test_train_cli.py`, `conftest.py` | Synthetic ICEYE GRDs with known σ⁰ (calibration recovers -8 dB and -22 dB within 0.1 dB); gates reject offset-DN and too-bright scenes; train → checkpoint → evaluate → map through the CLI |
| Golden | `test_golden.py` (`make test-golden`, needs the real data) | Package reproduces notebook 01 and 02 numbers |

`make check` (what CI runs): ruff, mypy strict, and the fast tests: 67 tests, 96% branch coverage.

## Golden results

Run on this phase's final code, with the CPU PyTorch build (ADR 0004):

| Check | Notebook (phase 1) | Package (phase 2) | Match |
|---|---|---|---|
| Tuned VV threshold; test IoU | -16.75 dB; 0.4641142766 | -16.75 dB; 0.4641142766 | exact |
| U-Net retrained from scratch with `floodintel train` (defaults): best epoch, cut-off | 32, 0.5 | 32, 0.5 | exact |
| Valid IoU / test IoU | 0.5921805310 / 0.5684230607 | 0.5921805310 / 0.5684230607 | exact |
| Bootstrap 95% interval of the IoU difference | +0.0704 to +0.1410 | +0.0704 to +0.1410 | exact |
| Weights (118 tensors) | notebook `unet_vv.pt` | package `unet_vv_pkg.pt` | bitwise equal |
| ICEYE Bangladesh (`iceye map`): water fraction threshold / U-Net | 4.996% / 9.431% | 4.996% / 9.431% | exact |
| ICEYE Bangladesh: agreement IoU | 0.38883092 | 0.38883095 | 8th decimal* |
| Calibration gates on the four phase 1 candidates (`iceye check` over HTTP) | Bangladesh kept; Assam, Irrawaddy, Nepal rejected | same | same decisions |

\* Notebook 03 stored U-Net probabilities as uint8 (×255) before applying the 0.5 cut-off; the
package compares the float probability, so a handful of pixels at exactly the boundary differ.

Retraining took 55 min (other work shared the 4 cores; the notebook took 47). Bitwise-equal
weights depend on the same thread count and PyTorch build; on other hardware, expect small
numeric differences and use the golden tests' tolerances as the yardstick.

## Decisions

- [ADR 0003](../adr/0003-package-structure.md): layout, dependencies, TOML configs, argparse CLI,
  checkpoint format, calibration gates, notebooks left unchanged.
- [ADR 0004](../adr/0004-cpu-only-pytorch.md): CPU-only PyTorch wheels.

## How to verify

```bash
make install
make check                     # lint, mypy, fast tests
make test-golden               # downloads Sen1Floods11; needs data/models/unet_vv*.pt for the U-Net cases
uv run floodintel train --out train.json     # ≈47 min on 4 CPU cores; writes data/models/unet_vv_pkg.pt
uv run floodintel evaluate --model data/models/unet_vv_pkg.pt
uv run floodintel iceye check /vsicurl/https://iceye-open-data-catalog.s3.amazonaws.com/data/scan-wide/ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW/ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW_GRD.tif
```
