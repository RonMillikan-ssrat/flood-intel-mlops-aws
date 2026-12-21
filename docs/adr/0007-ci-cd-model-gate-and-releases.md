# ADR 0007: CI/CD, the model smoke test and releases

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

After phase 4, the images and the compose stack were built and checked by hand, and the only
thing standing between a registered model and `champion` was its test-split IoU. A model can
score well and still be unusable: wrong output shape off the training size, no-data pixels
mapped as water, nondeterministic output. A promotion should also never depend on someone
remembering to run the stack before a release.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Image builds | Every push and pull request builds both images (`images` job in `ci.yml`), with the BuildKit layer cache in GitHub Actions, and runs `make stack-smoke` on them | Build only on main or on release: a broken Dockerfile would be found after merging |
| What the stack smoke test proves | The plumbing: image, compose, MLflow server, registry, promotion gate, inference through `models:/` URIs, git provenance. 4 chips, 1 epoch, ~1 min | A real training run in CI: 41 min of CPU per push for a number already pinned by the golden tests |
| Model smoke test | `floodintel model check`: contract (shape, NaN in/out, range, determinism, card) and behaviour (dark speckle is water, bright is land) on synthetic scenes, no dataset | Only IoU on Sen1Floods11: needs 677 MB of data and misses contract failures that do not move IoU |
| Gate | `registry promote` runs the model check on the challenger first; a failure rejects it before any comparison. `--no-model-check` exists and is recorded as `model_check = skipped` in the decision run | Check as a separate step only: easy to forget |
| Tiling | Measured and reported (`tile_seam_flips`), not gated | Gate on it: it depends on the ICEYE `pad` setting as much as on the model |
| Releases | Tag `vX.Y.Z` = `pyproject.toml` version (checked). The release workflow reruns `ci.yml` in full, then pushes both images to GHCR as `X.Y.Z` and `sha-<short>` with SBOM and provenance attestations, and creates a GitHub release listing the digests | Push on every main commit (`latest`): no stable name to deploy; release-please/semantic-release: more machinery than a hand-bumped version needs now |
| Models in releases | None: a release is code and images; models are versions in the registry | Bundling the champion checkpoint: couples a model version to a code version |

## Consequences

- A pull request that breaks a Dockerfile, the compose file, the server configuration or the
  registry flow fails CI.
- A challenger that is untrained, inverted or broken in its contract cannot become champion
  through `registry promote` without a recorded override.
- The pushed images are rebuilt in the release job from the layer cache of the tested build,
  not copied from it. With a full cache hit the layers are identical; after a cache eviction,
  the apt step could pick up a newer Debian patch release of `libexpat1` than the tested image
  had. Python dependencies are locked either way.
- The repository is private, so the GHCR packages are private and CI minutes count against the
  account's quota; the `images` job adds a few minutes per push.
- Pushing a tag is the only manual step of a release, and it is not automated here.
