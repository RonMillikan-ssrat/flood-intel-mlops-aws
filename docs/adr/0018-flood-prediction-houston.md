# ADR 0018: Predicting floods at Houston-area river gauges

- **Status:** Accepted; test years not scored yet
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
| | 2022 | 2 | 2 |
| | 2023 | 9 | 3 |
| | **total** | **79** | **28** |
| Test | 2024 | 64 | 12 |
| | 2025 | 5 | 3 |
| | 2026 (to Dec 28) | 7 | 4 |
| | **total** | **76** | **19** |

A flood is two or more readings at or above minor flood stage; a storm is a group of floods whose
starts follow each other within 48 h. Counted are the gauges with
readings on at least half the days: 36 in the training years, 45 in the test years. Three storms in 2025 are too few to train on.

NOAA's own list of crests could not be used: it has 32 floods for 2024, about half of them, and none since.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| What is predicted | The highest water level on each of the next 5 days, as a distribution; the chance of flooding is the part above flood stage | Flood yes or no: 28 storms are too few examples, while every day has a level |
| Period | Train 2018-10 to 2023, test 2024 and 2025 (2026: see "The forecast archive"). Model choices are made inside the training years, leaving one year out at a time | Train 2025, test 2026: 3 and 4 storms. A random split: puts one storm on both sides |
| Forecast input | The National Water Model's medium-range forecasts *as issued*, archived by Google since 2018 | Its retrospective run (1979 to January 2023): driven by observed weather, so a model would learn from rain it could not have known. NOAA's bucket on AWS: keeps four weeks |
| Other input | Gauge readings up to the time the forecast was issued, gauge properties, season | Radar or rain gauges: later, if this works |
| First model | Gradient-boosted trees, one for all gauges, on levels relative to each gauge's flood stage | A neural network: too much freedom for so few storms. One model per gauge: most have flooded twice or less |
| Gauges | Readings on at least half the days of the period. The daily run and the test may include gauges the training did not have; they are scored separately | All 51: a gap in the record would look like a dry spell |

## What counts as success

Fixed before the test years are looked at. On 2024 and 2025 the predicted chance of flooding has to
beat both baselines, by Brier score, with the 95% interval of the gain above zero when whole storms
are resampled:

1. **Persistence:** the level stays what it is.
2. **The National Water Model alone:** its flow turned into a level with a curve per gauge, fitted on
   the training years.

Also reported, by days ahead: the error of the level in feet, floods found and false alarms, and
whether a stated 30% happens 30% of the time. The test years are scored once.

If it does not beat them, that is the result, and the daily run publishes the better baseline.

## Limits known now

- **Few gauges carry the training floods.** The San Bernard River near Boling has 18 of the 79, and
  17 of the 36 gauges have none. Results are given with and without Boling.
- **City bayous rise within hours of the rain**, and rarely flooded in the training years. A daily
  forecast from a river model will likely say little about them. Rivers are where it can help.
- **The National Water Model changed** during these years. Errors are compared before and after each
  new version, before one model is trained across them.
- **Flood stage is not flood damage.** It is the level NOAA set for each gauge.

## The forecast archive

`bigquery-public-data.national_water_model.medium_range_channel_rt`, 2,380 TiB, one partition per
month, clustered by river reach. [`scripts/nwm_extract.py`](../../scripts/nwm_extract.py) read it on
2026-12-30 for 44 gauges: 823 GiB, inside the free allowance, in a Google project without billing.

- **It starts on 2018-09-17**, so all 28 training storms have forecasts. One training day is missing.
- **2026 cannot be tested.** 228 of its days are missing, January 26 to July 26 in one piece, and with
  them the forecasts of all four storms. Decided on 2026-12-30, before any test year was scored: the
  test is 2024 and 2025. That is 65 floods in 13 storms, 11 of them in 2024.
- **NOAA lists no river reach for 8 of the gauges.** USGS gave one for 7 and agreed with NOAA on 35 of
  the 37 it could be checked on. Highland Bayou (HGLT2) has none and is left out.
- **The reach at Humble (HMMT2) is blank.** The sum of the West Fork at Porter, Spring Creek and
  Cypress Creek, which meet just above it, takes its place.
- **It changes with the model's versions:** one member to 2019-06, seven after, three from January to
  May 2021, six from 2023-09-21; steps of 3 h until 2021-04-20, then 1 h.

## The model, and its score on the training years

The code is [`prediction/`](../../prediction). The recipe was locked on 2026-12-30: the mean of
boosted trees on the change of level and a logistic regression, on the same inputs, issued once a day
at 12 UTC. It was chosen among about ten variants by its score on these years, so the numbers below
favour it a little; the test years are the fair judgement.

Each year was predicted by a model that saw nothing of it, at any step. Brier skill: 0 is always the
average rate, 1 is perfect. The baselines use the conversion from level to chance, of those tried,
that made them strongest.

| Days ahead | Level stays | National Water Model | Model | Gain over level stays | Gain over the National Water Model |
|---|---|---|---|---|---|
| 1 | 0.712 | 0.489 | 0.744 | +0.032 (+0.011 to +0.058) | +0.255 (+0.133 to +0.402) |
| 2 | 0.368 | 0.257 | 0.471 | +0.103 (+0.027 to +0.197) | +0.214 (+0.112 to +0.332) |
| 3 | 0.204 | 0.182 | 0.331 | +0.128 (+0.028 to +0.251) | +0.150 (+0.038 to +0.288) |
| 4 | 0.125 | 0.155 | 0.250 | +0.125 (+0.030 to +0.248) | +0.095 (-0.013 to +0.229) |
| 5 | 0.083 | 0.144 | 0.192 | +0.109 (+0.021 to +0.221) | +0.049 (-0.034 to +0.128) |
| **1 to 5** | **0.298** | **0.245** | **0.398** | **+0.099 (+0.026 to +0.192)** | **+0.152 (+0.071 to +0.252)** |

- **Rivers not yet flooding** are much harder: 0.141, against 0.025 and 0.044.
- **Without Boling** the gains hold: +0.101 (+0.012 to +0.229) and +0.131 (+0.037 to +0.251).
- **The chances can be taken at their word:** where it said 53%, it flooded 57% of the time; 92%, 90%.
- **The level itself** is off by 0.5 ft one day ahead and 1.1 ft five days ahead on average, and by 2.5
  and 6.8 ft at high water. It is not a forecast of the crest.

## The test

`python -m floodcast test` scores the saved model on 2024 and 2025 and refuses to do it a second time
without a reason, which it records.

## Open

- Where the daily run gets its forecasts: NOAA's bucket on AWS has the short-range forecast;
  whether it has the medium range is to be checked.
