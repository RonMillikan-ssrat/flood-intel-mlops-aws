# ADR 0016: AWS runs use the jointly trained model instead of v1

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

The model of [ADR 0014](0014-stripmap-scenes-for-training.md), `floodintel-resunet-joint2`, was
ready for a trial after [ADR 0015](0015-desert-flag-and-model-check.md). The trial (run
`trial-joint2`, release 0.7.0) mapped the 11 scenes of 2026-08-17 to 2026-09-04 next to v1's maps:
8 mapped, 3 refused by the calibration gate, none failed, no monitoring findings, 25 minutes.

| Scene | Known water found: v1 | New | Dry land marked: v1 | New |
|---|---|---|---|---|
| East Java, QW86FH | 3.8% | 83.9% | 0.00% | 0.3% |
| Sundarbans, TGZMP3 | 19.4% | 58.8% | 0.05% | 1.0% |
| Strait of Malacca, W22JF3 | 0.0% | 94.9% | 0.00% | 7.5% |
| Lake Victoria, KXZ4Q1 (training scene) | 1.7% | 29.2% | 0.01% | 2.2% |
| Caspian shore, V0JPV3 | 0.0% | 81.3% | 0.00% | 3.0% |
| Namib, K7DG7C (desert) | 0.0% | 99.8% | 0.31% | 11.1% |
| Atacama, 67Z6P0 (desert) | 14.7% | 15.7% | 21.4% | 2.3% |
| TYFTB0 (desert, training scene) | no water | no water | 0.00% | 0.1% |
| **Pooled** | 6.6% | 50.6% | 9.1% | 2.6% |

V0JPV3's shore has moved since the public maps were made, so its scores are rough. v1's 9.1% is
nearly all Atacama.

## Decision

The owner chose the new model on 2026-12-26. `scripts/aws_job.sh` uses it, with its own monitoring
profile, unless `MODEL` says otherwise.

| Topic | Decision | Alternatives considered |
|---|---|---|
| Why | v1 misses nearly all water in most ICEYE scenes; a map without water is no use for floods | Keep v1: marks less dry land outside deserts |
| How | By hand, on the ICEYE scores | `registry promote`: compares on Sen1Floods11 only, where the two are level (0.553 against 0.568, no clear difference) |
| Going back | `MODEL` and `PROFILE` for one run, or the two defaults for good; v1, its profile and its maps stay in the bucket | |
| Local runs (`iceye map`, Airflow, Kubeflow) | Unchanged: they use the MLflow champion, v1 | Registering the new model there: possible later ([ADR 0017](0017-promotion-gate-with-iceye.md)) |

## Consequences

- More dry land is marked than before in 7 of the 8 scenes, up to 8% outside deserts. Deserts are flagged.
- Mapping is slower: in the trial, four wide scenes took 23 minutes each and the others 5 to 6, seven
  at a time. The run took 25 minutes and cost about $0.28 (estimate). v1 was not timed on the same
  scenes in one run; its run of 5 new maps took about 10 minutes and $0.12.
- Dates already mapped with v1 are mapped again the first time they are asked for: a map is reused
  only for the same model. The trial's 8 maps count.
- Finding *floods* on ICEYE scenes is still not measured, for either model.
- The status page shows the model by its name, without a validation IoU: that number is from
  Sentinel-1 chips and is not what this model was chosen for.
