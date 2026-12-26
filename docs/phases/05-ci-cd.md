# Phase 5: CI/CD

**Goal:** what was checked by hand in phase 4 is checked on every push, a model has to pass a
smoke test before it can become champion, and a release is one tag away. Decisions:
[ADR 0007](../adr/0007-ci-cd-model-gate-and-releases.md).

## What was added

| File | Purpose |
|---|---|
| `src/floodintel/modelcheck.py` | The model smoke test: contract, behaviour and tiling checks on synthetic speckle scenes |
| `src/floodintel/cli.py` | `floodintel model check` (exit 3 on failure); `registry promote` runs it first, `--no-model-check` to skip (recorded) |
| `src/floodintel/promotion.py` | `decide(..., model_check=...)`: a failed check rejects before any comparison |
| `tests/test_modelcheck.py` | Each check against a fake model with exactly the defect it is meant to catch |
| `.github/workflows/ci.yml` | New `images` job: build both images (GitHub Actions layer cache), `make stack-smoke`; callable from the release workflow |
| `.github/workflows/release.yml` | Tag `vX.Y.Z` -> version check -> full CI -> push to GHCR with SBOM and provenance -> GitHub release |
| `scripts/stack_smoke.sh` | Now also: model check, gate rejects the 1-epoch model, override, provenance from the image's label; prints server logs on failure |
| `compose.yaml` | `FLOODINTEL_IMAGE_PREFIX` to run released GHCR images |

## Pipelines

```text
push / pull request                      tag vX.Y.Z
-------------------                      ----------
ci.yml                                   release.yml
  check:  ruff, mypy, CLI, 100 tests       version: tag == pyproject version?
  images: build floodintel, mlflow         ci:      ci.yml, all of it
          make stack-smoke                 publish: push images to ghcr.io/<owner>/flood-intel-mlops/
                                                    floodintel{,-mlflow}:{X.Y.Z, sha-<short>}
                                                    + SBOM + provenance
                                                    GitHub release with digests and notes
```

## The model smoke test

| Kind | Check | Limit | Catches |
|---|---|---|---|
| contract | `card` | 0 < cut-off < 1; -60 <= lo < hi <= 30 dB | a corrupted or hand-edited card |
| contract | `shape` | output shape = input shape, for 301 x 413 | padding and cropping bugs |
| contract | `nan_in_nan_out` | NaN pixels stay NaN | no-data mapped as water or land |
| contract | `probability_range` | finite, within [0, 1] | a missing sigmoid |
| contract | `deterministic` | two runs bitwise equal | dropout or batch norm in training mode |
| behaviour | `dark_is_water` | >= 95% water at -25 dB (4-look speckle) | inverted labels or scaling, untrained model |
| behaviour | `bright_is_land` | <= 5% water at -10 dB; reported only for a network trained on ICEYE ([ADR 0015](../adr/0015-desert-flag-and-model-check.md)) | the same, the other way |
| behaviour | `iceye_land_is_land`, `iceye_sea_is_water` (only for a network trained on ICEYE) | <= 20% and >= 70% water in five real ICEYE chips | the same |
| tiling | `tile_seam_flips` | reported only | too little tile overlap |

Measured, from the checkout (the champion gives the same values in the container, through
`models:/floodintel-unet-vv@champion`):

| Model | dark_is_water | bright_is_land | tile_seam_flips (128-px tiles, pad 32) | Result |
|---|---|---|---|---|
| v1, seed 0 (champion) | 0.9999 | 0.0 | 0.018% | pass |
| v2, seed 1 | 1.0 | 0.0 | 0.43% | pass |
| 1 epoch, 4 chips (what the stack smoke test trains) | 1.0 | **0.946** | 0 | **fail**: calls almost everything water |

The tests fake one defect per check (cropped output, NaN filled with 0.5, logits instead of
probabilities, random noise, inverted, constant output, bad cards) and assert that exactly the
expected checks fail.

## Finding: tile seams in ICEYE maps

`tile_seam_flips` showed that tiled inference is not exactly tile-independent at the ICEYE
default `pad = 32`. The U-Net's receptive field is +-94 px; 99.9% of the input-gradient weight
lies within +-32 px, so the effect is small, but not zero. On the real Bangladesh scene
(TGZMP3, 451 M valid pixels, 1024-px tiles), champion v1:

| | pad 32 (default, phase 2-4 maps) | pad 64 |
|---|---|---|
| U-Net water fraction | 9.4313% | 9.4340% |
| Threshold water fraction | 4.9960% | 4.9960% |
| Agreement IoU | 0.38883 | 0.38874 |
| Mask pixels that differ | | 52,438 = 0.0116%, all within 64 px of a tile seam |
| Probability change >= 10 percentage points | | 0.025% of pixels (max 80) |

The default is unchanged in this phase: changing it changes every map produced so far (they
are pixel-identical to notebook 03 now), so it is a decision to make on purpose. A larger pad
also costs compute: with 1024-px tiles, pad 64 processes (1152/1088)^2 = 1.12 times the pixels
of pad 32 (not timed here).

**Decided in v0.1.0:** the default is now pad 64, after timing it and comparing both against an
untiled reference on three scenes ([phase 6](06-orchestration.md#tile-padding-32---64)).


## Caveats

- The release workflow has not run: it needs a version bump and a tag. Locally verified:
  actionlint; its shell steps run with a stub `gh` (image names lower-cased, notes rendered,
  a tag/version mismatch rejected).
- The CI `images` job failed twice on GitHub before passing; both causes were in
  `scripts/stack_smoke.sh` and neither showed locally:

  | Commit | CI failure | Cause | Fix |
  |---|---|---|---|
  | `46feeba` | `S1Hand/Ghana_103272_S1Hand.tif: No such file or directory` | loading fetches only the split CSVs, not chips; locally the full dataset was present | `floodintel data download --max-chips 4` first (`75c4c08`) |
  | `75c4c08` | `write /dev/stdout: broken pipe` | `cmd \| grep -q` under `pipefail`: grep exits at its first match while cmd is still writing | output captured, matched with a here-string (`e4db163`) |

  First green run (`e4db163`): `check` 1 min 18 s; `images` 4 min 35 s, of which floodintel
  image 137 s, MLflow image 27 s (layer cache from the two earlier runs) and stack smoke test
  86 s.
- In CI the jobs run as UID 1001, which has no entry in the image's `/etc/passwd`, so MLflow
  logs `getpwuid(): uid not found: 1001` while resolving its user tag. It is a warning only.
- Released images are rebuilt from the tested build's layer cache, not copied (ADR 0007).
- The behaviour checks use synthetic speckle, not real scenes: they catch a model that has no
  idea, not one that is slightly worse. Accuracy remains `evaluate` and the promotion
  comparison.
- No release has been made: the version is still 0.0.1.

## How to verify

```bash
make check                                   # 100 tests, includes test_modelcheck.py
uv run floodintel model check --model data/models/unet_vv_pkg.pt
make images stack-up stack-smoke             # what the CI images job runs
docker compose run --rm floodintel model check --model models:/floodintel-unet-vv@champion
uvx --from actionlint-py actionlint          # workflow lint
```
