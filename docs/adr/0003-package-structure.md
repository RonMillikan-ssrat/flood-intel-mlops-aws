# ADR 0003: Package structure, configuration and CLI

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

Phase 1 left three notebooks with the same code copied between them (U-Net definition, input
scaling, tiled inference) and with decisions that only exist as prose in a notebook cell
(ICEYE calibration and the reasons to reject a scene). The next phases (tracking, containers,
orchestration) need one importable, tested implementation and a command-line entry point.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Layout | One module per concern in `src/floodintel/`: `metrics`, `scaling`, `threshold`, `model`, `inference`, `train`, `evaluate`, `sen1floods11`, `iceye`, `config`, `cli` | Subpackages now: premature at ~800 lines |
| Runtime dependencies | `numpy`, `torch`, `rasterio` are project dependencies (no longer a dependency group) | Optional extras: the package *is* the model, so a torch-less install has no use |
| Configuration | Frozen dataclasses loaded from TOML (`tomllib`), unknown keys and wrong types rejected with the key name | pydantic: one more dependency for what ~60 lines do; Hydra: far more than needed |
| CLI | `argparse`, one `floodintel` command with subcommands; JSON on stdout, logs on stderr; exit 0 ok, 2 bad input/config, 3 calibration gate failed | click/typer: nicer help output, one more dependency |
| Checkpoints | `{format, card, state_dict}`: the card holds architecture size, input scaling and cut-off; loading checks `format` and uses `weights_only=True` | Bare `state_dict`: lets a model run with the wrong scaling, silently |
| ICEYE gates | `iceye check` samples pixels and refuses scenes whose DN looks offset or whose median σ⁰ is implausible; `iceye map` refuses them unless `--force` | Map everything: phase 1 showed this produces "no water" without any error |
| Notebooks | Left unchanged as the phase 1 record. Golden tests check that the package reproduces their saved numbers | Rewriting notebooks to import the package: loses the record of what was actually run |
| rasterio typing | rasterio has no type information; it is confined to `sen1floods11.py` and `iceye.py`, with a mypy override | Hand-written stubs: maintenance for little gain |

## Consequences

- `floodintel train` with default settings reproduces notebook 02's weights exactly (same random
  draw order, same data order, same thread count); `make test-golden` checks the resulting
  test IoU against `notebooks/outputs/02_unet_results.json`.
- CI now has to install PyTorch, so the CI install gets heavier (see ADR 0004 for the wheel source).
- Every result-producing command writes JSON, which is what phase 3 (MLflow tracking) will log.
