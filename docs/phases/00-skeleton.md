# Phase 0: Project skeleton

**Goal:** before any science code exists, make it cheap to do the right thing. Tests, linting and
CI are in place from the first commit, so every later phase adds code into a system that already
checks itself.

## What was added

| File | Purpose |
|---|---|
| `pyproject.toml` | Single source of project config: dependencies, pytest, coverage, ruff, mypy |
| `uv.lock` | Exact, locked dependency versions, so CI and every laptop install the same thing |
| `.python-version` | Pins Python 3.12 (broadest wheel support for PyTorch and rasterio) |
| `src/floodintel/` | The installable package, in a `src/` layout |
| `tests/` | pytest suite |
| `.pre-commit-config.yaml` | Checks that run on `git commit` |
| `Makefile` | Short, memorable commands (`make check`, `make test`) |
| `.github/workflows/ci.yml` | Runs lint, type-check and fast tests on every push |

## Choices and why

| Choice | Alternatives | Why this one |
|---|---|---|
| **uv** | pip + venv, Poetry, conda | Fast, one tool for Python versions, envs and lockfiles; `uv sync --locked` fails CI if the lockfile is stale |
| **`src/` layout** | Flat package at repo root | Tests import the *installed* package, not whatever is in the working directory, which catches packaging bugs early |
| **pytest with `--strict-markers`, `filterwarnings = error`** | Default pytest settings | Typos in markers and new deprecation warnings fail loudly instead of drifting |
| **Coverage with branch measurement** | Line coverage only | Untested `if` branches show up |
| **Markers `slow` and `network`** | One undifferentiated suite | CI runs the fast set on every push; data-downloading tests run separately |
| **ruff** (lint + format) | flake8 + isort + black | One fast tool, one config |
| **mypy `strict`** on `src/` only | No typing, or strict everywhere | Production code is typed; notebooks stay exploratory |
| **nbstripout** hook | Commit notebooks with outputs | Output cells make diffs unreadable and can leak large images into git |
| **`check-added-large-files`** | Rely on `.gitignore` | Second guard against committing rasters or model weights |
| **dependency groups** (`dev` now; `notebooks`, `ml` later) | One flat dependency list | The production image will not ship Jupyter or test tools |

## Tests in this phase

`tests/test_package.py` checks that the package imports, has a valid version, and is loaded from
`src/`. These are small, but they fail on a broken build config or a shadowed import, which are
the bugs that otherwise surface only in CI or in a container.

## How to verify

```bash
make install
make check
```

Expected: ruff and mypy report no issues; pytest passes 3 tests with 100% coverage.
