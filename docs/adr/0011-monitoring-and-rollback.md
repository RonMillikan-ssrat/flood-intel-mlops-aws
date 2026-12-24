# ADR 0011: Monitoring mapped scenes, and rolling back a promotion

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The champion maps ICEYE scenes for which there are no labels, so its accuracy cannot be measured
where it is used. What can be watched is whether new scenes look like the ones the system was
checked on, whether the model answers as it did, and whether the same scene still gets the same
answer. Every map already writes a summary (calibration result, median σ⁰, water fractions,
agreement with the threshold). The data rate is low: ICEYE's open data has one or two scan-mode
scenes a month (41 from January 2024 to September 2026), so most days have none.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| What is monitored | The per-scene summaries mapping writes: calibrated median σ⁰ and the DN floor ratio (inputs); U-Net and threshold water fractions and their agreement (predictions); gate results; processor versions | Pixel histograms per scene: larger records and a new mapping output for little more, given how few scenes there are; Evidently or similar: a dependency for a handful of statistics |
| Reference | A *profile* built once from a period's summaries (`monitor profile`): here the phase 7 backfill, 41 scenes, 29 mapped with v1, tile 1024, padding 64 | A rolling window: drifts along with the data it is meant to catch |
| Per-scene checks | Range (outside everything in the reference by more than float noise: warn); unknown processor version (warn); **canary**: a reference scene mapped again with the same model, tile and padding must give the same water fraction (1e-4) and median σ⁰ (0.01 dB): alert | Statistical tests only: at this data rate they cannot see a few dB (below) |
| Window checks | Shift: KS statistic with a permutation p-value (< 0.01), **only from 20 scenes on**; gate rate: binomial tail of the rejections at the reference rate (< 0.01) | Mann-Whitney: about the same power for shifts, blind to spread changes, and scipy is not a runtime dependency |
| A new model | Its maps of reference scenes are compared and reported as information (median change in water fraction), not as an alert: a new model is meant to answer differently | Alert on any change: every promotion would page someone |
| Where it runs | `monitor check` on files, directories, s3:// prefixes or run reports; `cloud map --profile` checks each cloud run (`runs/<id>/monitoring.json`); a `monitor` task after `report` in the daily Airflow DAG | A separate monitoring service: nothing to watch between runs |
| Alerts | Exit code 4 (fails the Airflow task, marks the cloud VM's result); optional webhook (`FLOODINTEL_ALERT_WEBHOOK`, JSON `{"text": ...}`, the format Slack's and most chat webhooks accept) | E-mail: needs a mail server or service account |
| Rollback | `registry rollback --reason`: `champion` back to the version it replaced (promotion records `replaced_by`), or `--to N`; the rolled-back version is tagged with the reason, and the rollback is a run in the promotion experiment | Re-promoting the old version through the gate: the gate compares on Sen1Floods11, which is not where the problem was seen |

## How sensitive the window checks are

Measured on the backfill: windows drawn from the 29 gate-passed scenes, a known shift applied,
400 trials each. Drawing from the same scenes as the reference makes these upper bounds.

| Drift | 10 scenes (~6 months) | 20 scenes | 40 scenes (~2+ years) |
|---|---|---|---|
| Calibrated σ⁰ +1 dB | 1% | 2% | 6% |
| Calibrated σ⁰ +3 dB | 43% | 72% | 94% |
| U-Net water fraction ×2 | 5% | 6% | 6% |

The scenes differ too much from one another (median σ⁰ standard deviation 3.9 dB) for a few
dozen of them to show a small change. Hence the 20-scene minimum, and the weight on per-scene
checks: the gate, ranges, processor versions, and canaries, which catch any change in
calibration or inference exactly.

## Consequences

- A calibration bug of a few dB in *new* products would not be seen by the window checks; only
  the gate's bounds catch gross ones. Canaries catch it in *our* processing, not ICEYE's.
- The profile must be rebuilt when the model, tiling or gate changes (canaries only compare like
  with like; the gate rate is the reference's).
- Distribution checks mean something only over long periods: run `monitor check` over all maps
  since the reference, quarterly or yearly.
- Rolling back needs only the registry. Maps already made stay; the next runs use the restored
  champion, and their file names carry its version.
