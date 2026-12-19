# ADR 0002: Python tooling baseline

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

The team is mostly scientists. The tooling must keep the production code reliable without
making notebook work painful, and must install identically on laptops, in CI and in containers.

## Decision

- **uv** manages the Python version, the virtual environment and a committed `uv.lock`.
- Python **3.12**, pinned in `.python-version`.
- **pytest** from the first commit, with `slow` and `network` markers.
- **ruff** for lint and format; **mypy strict** for `src/` only.
- **pre-commit** runs these checks locally; **GitHub Actions** runs them again in CI.

## Consequences

- `uv sync --locked` in CI fails if someone changes dependencies without updating the lock.
- Notebooks are linted lightly, so scientists are not blocked by style rules while exploring.
- Moving code from notebooks into `src/` means meeting the stricter typing bar. That is intended.
