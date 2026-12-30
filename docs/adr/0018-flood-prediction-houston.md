# ADR 0018: Predicting floods at Houston-area river gauges

- **Status:** Proposed
- **Date:** 2026-12-30

## Context

Phase 10 is to say how likely each river gauge is to reach flood stage in the next 1 to 5 days. The
first idea was to train on 2025 and test on 2026. Before building it,
[`scripts/flood_feasibility.py`](../../scripts/flood_feasibility.py) counted the floods that
happened, from USGS gage-height readings at the 51 gauges in the area with a NOAA flood stage:

| Period | Year | Floods | Storms |
|---|---|---|---|
| Training | 2018 (Oct-Dec) | 13 | 3 |
| | 2019 | 33 | 7 |
| | 2020 | 8 | 5 |
| | 2021 | 14 | 8 |
| | 2022 | 4 | 3 |
| | 2023 | 9 | 3 |
| | **total** | **81** | **29** |
| Test | 2024 | 65 | 12 |
| | 2025 | 5 | 3 |
| | 2026 (to Dec 28) | 8 | 5 |
| | **total** | **78** | **20** |

A flood is two or more readings at or above minor flood stage; a storm is a group of floods whose
starts follow each other within 48 h. Three storms in 2025 are too few to train on.

NOAA's own list of crests could not be used: it has 32 of the 65 floods of 2024, and none since.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| What is predicted | The highest water level on each of the next 5 days, as a distribution; the chance of flooding is the part above flood stage | Flood yes or no: 29 storms are too few examples, while every day has a level |
| Period | Train 2018-10 to 2023, test 2024 to 2026. Model choices are made inside the training years, leaving one year out at a time | Train 2025, test 2026: 3 and 5 storms. A random split: puts one storm on both sides |
| Forecast input | The National Water Model's medium-range forecasts *as issued*, archived by Google since 2018 | Its retrospective run (1979 to January 2023): driven by observed weather, so a model would learn from rain it could not have known. NOAA's bucket on AWS: keeps four weeks |
| Other input | Gauge readings up to the time the forecast was issued, gauge properties, season | Radar or rain gauges: later, if this works |
| First model | Gradient-boosted trees, one for all gauges, on levels relative to each gauge's flood stage | A neural network: too much freedom for 29 storms. One model per gauge: most have flooded twice or less |
| Gauges | Readings on at least half the days of the period. The daily run and the test may include gauges the training did not have; they are scored separately | All 51: a gap in the record would look like a dry spell |

## What counts as success

Fixed before the test years are looked at. On 2024 to 2026 the predicted chance of flooding has to
beat both baselines, by Brier score, with the 95% interval of the gain above zero when whole storms
are resampled:

1. **Persistence:** the level stays what it is.
2. **The National Water Model alone:** its flow turned into a level with a curve per gauge, fitted on
   the training years.

Also reported, by days ahead: the error of the level in feet, floods found and false alarms, and
whether a stated 30% happens 30% of the time. The test years are scored once.

If it does not beat them, that is the result, and the daily run publishes the better baseline.

## Limits known now

- **Few gauges carry the training floods.** The San Bernard River near Boling has 18 of the 81, and
  30 gauges have none. Results are given with and without Boling.
- **City bayous rise within hours of the rain**, and rarely flooded in the training years. A daily
  forecast from a river model will likely say little about them. Rivers are where it can help.
- **The National Water Model changed** during these years. Errors are compared before and after each
  new version, before one model is trained across them.
- **Flood stage is not flood damage.** It is the level NOAA set for each gauge.

## Open

- The names, dates and gaps of the archive in BigQuery, and what the extraction costs. It is read
  once, with a byte limit on each query; the result, a small table for these reaches, is stored in
  the project's S3 bucket.
- Where the daily run gets its forecasts: NOAA's bucket on AWS has the short-range forecast;
  whether it has the medium range is to be checked.
