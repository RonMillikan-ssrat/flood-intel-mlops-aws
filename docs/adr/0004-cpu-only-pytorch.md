# ADR 0004: CPU-only PyTorch wheels

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

From phase 2 on, `torch` is a runtime dependency and CI must install it. On Linux, the PyPI
`torch` wheel depends on the CUDA runtime packages (`nvidia-*`, `triton`): about 3 GB that every
CI run, laptop and (phase 4) container image would download, although nothing in this project
uses a GPU. Phase 1 trained the U-Net on 4 CPU cores in 47 minutes.

## Decision

Resolve `torch` from PyTorch's CPU wheel index, pinned in `pyproject.toml`:

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true   # only torch comes from this index; everything else from PyPI
```

The lockfile then records `torch 2.16.0+cpu` for Linux and Windows and the standard wheel on
macOS (which has no CUDA build), with no `nvidia-*` or `triton` packages.

## Consequences

- Smaller, faster installs in CI and in the phase 4 images.
- Installing needs `download.pytorch.org` and `download-r2.pytorch.org` (where the wheels are
  served from) to be reachable, in addition to PyPI.
- GPU training later needs a deliberate change: a second index for a CUDA build, selected by a
  uv extra or a separate lock, recorded in a new ADR.
- The phase 1 notebooks ran on the PyPI build; the golden tests check that results are unchanged
  on the CPU build.
