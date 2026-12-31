# floodcast

The chance that a Houston-area river gauge reaches flood stage in each of the next 5 days. Design,
success criteria and results: [ADR 0018](../docs/adr/0018-flood-prediction-houston.md).

```bash
cd prediction
uv run python -m floodcast cv   --data ../data   # each training year held out in turn (~3 min)
uv run python -m floodcast fit  --data ../data   # all training years -> data/prediction/model.pkl
uv run python -m floodcast test --data ../data   # 2024 and 2025: once
uv run python -m floodcast compare  --data ../data --date 2026-12-29   # live files = archive?
uv run python -m floodcast forecast --data ../data   # today; reads 10 GB, meant for AWS
uv run pytest -q
```

The data come from `scripts/flood_feasibility.py` (river levels) and `scripts/nwm_extract.py`
(forecasts as issued).
