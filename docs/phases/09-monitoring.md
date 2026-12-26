# Phase 9: Monitoring

> **In this repository (the AWS copy)** paths are `s3://` and the job launcher is
> `scripts/aws_job.sh` ([docs/aws.md](../aws.md)); the measurements below were made on Google Cloud.

**Goal:** notice when the mapping system stops behaving like it did when it was checked: new
scenes unlike the reference (inputs), the model answering differently (predictions), the same
scene getting another answer (canaries). Alert when that happens, and be able to undo a bad
promotion. Decisions: [ADR 0011](../adr/0011-monitoring-and-rollback.md).

There are no labels for ICEYE scenes, so nothing here measures accuracy. Accuracy is measured
on Sen1Floods11 at promotion (phase 3); this phase watches what can be seen without labels.
(Since then, cloud runs also score each map against public maps of *permanent* water:
[accuracy of the maps](../accuracy.md).)

## What was added

| File | Purpose |
|---|---|
| `src/floodintel/monitoring.py` | Profile from map summaries; checks: range, processor, canary, shift (KS, permutation p), gate rate (binomial), model change; alert text |
| `src/floodintel/cli.py` | `monitor profile`, `monitor check` (exit 4 on alerts, 5 without a profile; webhook), `registry rollback`, `cloud map --profile` |
| `src/floodintel/tracking.py` | `previous_champion`, `rollback` |
| `src/floodintel/storage.py` | `find`: files under a local directory or gs:// prefix |
| `src/floodintel/cloud.py` | Map file names for a model published from a file path (its `/` made subdirectories) |
| `airflow/dags/iceye_water_maps.py` | A `monitor` task after `report`; report rows carry their summary's path |
| `scripts/rollback_drill.py` | Mistaken promotion, then rollback, on a throwaway registry; checks the result |
| `scripts/gcp_job.sh` | `PROFILE=...` checks the cloud run |
| `scripts/airflow_smoke.sh` | Also checks the monitor task's result |
| `monitoring/profile-backfill1.json` | The reference profile, versioned (7.7 KB); a copy is in the bucket at `gs://<project>-floodintel/monitoring/profile.json` |
| `Makefile` | `monitor-profile` (rebuild it), `monitor-install` (copy for Airflow), `monitor-check`, `rollback-drill` |
| `tests/test_monitoring.py`, additions to `test_tracking.py`, `test_cloud.py`, `airflow/tests` | 17 + 4 + 3 tests, and the DAG's shape |

## How it works

```text
 map summaries (water_*.json)            reference period (here: phase 7 backfill, 41 scenes)
   from iceye map, cloud map, Airflow          │ floodintel monitor profile
              │                                ▼
              └──> floodintel monitor check <── profile.json: values per feature, gate pass
                     │                           rate, processors, each scene's answer (canary)
                     ▼
         report: findings  alert | warn | info  ──> exit 4, webhook
```

| Check | Looks at | Finding |
|---|---|---|
| range | each scene, each feature | **warn**: outside everything in the reference by more than float noise (1e-4; 0.01 dB for σ⁰) |
| processor | each scene | **warn**: an ICEYE processor version the reference does not have |
| canary | reference scenes mapped again with the same model, tile, padding | **alert**: water fraction off by > 1e-4 or median σ⁰ by > 0.01 dB |
| model | maps by another model version | **info**: which, and its median change on reference scenes |
| shift | 20+ scenes, each feature | **alert**: KS permutation p < 0.01 |
| gate rate | the window | **alert**: that many rejections have p < 0.01 at the reference rate |

Features: the calibrated median σ⁰ and the DN floor ratio (inputs, from the gate); U-Net and
threshold water fractions and their agreement (predictions). Scenes the gate rejected count for
the gate rate only: their medians (up to +13 dB) would swamp everyone else's.

## The reference

`monitoring/profile-backfill1.json`, from the backfill's 41 summaries (copied from the bucket).
It is in the repository so that a rebuilt profile is a reviewed diff, and in the bucket for the
cloud jobs; the numbers come from ICEYE's open data.

| | |
|---|---|
| Period | 2024-01-31 to 2026-09-25 (33 days with scenes) |
| Scenes | 41; 29 mapped, gate pass rate 70.7% |
| Model, setup | `models:/floodintel-unet-vv/1`, tile 1024, padding 64 |
| Processors | ICEYE_P_1.13.9, 1.17.5, 1.18.1, 1.18.2 |

That profile describes v1's maps. Every model needs its own: `monitoring/profile-joint2.json` is
the one of `floodintel-resunet-joint2`, from the same 41 scenes
([ADR 0015](../adr/0015-desert-flag-and-model-check.md)).

## What was measured

**How much the window checks can see.** Windows drawn from the 29 gate-passed scenes, a known
change applied, 400 trials each (an upper bound: the window comes from the reference's scenes):

| Change | 5 scenes | 10 | 20 | 40 |
|---|---|---|---|---|
| none (false alarms, KS) | 0% | 0% | 0% | 0% |
| calibrated σ⁰ +1 dB | 1% | 1% | 2% | 6% |
| calibrated σ⁰ +2 dB | 5% | 17% | 24% | 38% |
| calibrated σ⁰ +3 dB | 15% | 43% | 72% | 94% |
| U-Net water fraction ×2 | 4% | 5% | 6% | 6% |

At one or two scenes a month, 20 scenes is a year. The scene medians spread with a standard
deviation of 3.9 dB, so small changes disappear among them, and the water fractions (median
1%, many near 0) barely move when doubled. A rank test (Mann-Whitney) did about the same. So
the shift check needs 20 scenes, and per-scene checks do the daily work.

Before the 20-scene minimum, splitting the backfill at random into reference and window (100
splits) raised an alert in 2 of 100 5-scene windows and 9 of 100 10-scene windows, with no
drift at all. 5 of the 9 were gate-rate alerts, partly an effect of splitting: rejections drawn
into the window are missing from the reference, whose rate then falls.

**A canary, for real.** The backfill scene QW86FH was mapped again through `cloud map` with the
same published v1, on this 4-core container instead of the 32-core VM, with today's code:

| | Backfill (GCP VM, phase 7) | Re-run (here, phase 9) |
|---|---|---|
| U-Net water fraction | 0.01065440479009027 | 0.01065440479009027 |
| Threshold water fraction | 0.055722504837855624 | same |
| Agreement IoU | 0.15198241687879196 | same |
| Median σ⁰ | -6.658901691 dB | -6.658902645 dB (1e-6 dB apart) |

Identical, so the canary's tolerances leave room only for float noise. `monitor check` on the
re-run: no findings. 3 minutes for a 717 MB scene.

**A different model on the same scene.** The seed-1 model of phase 3 (valid IoU 0.5843 vs
0.5922, test 0.5644 vs 0.5684: nearly as good on Sen1Floods11) on the same scene:

| | v1 (seed 0) | seed 1 |
|---|---|---|
| U-Net water fraction | 1.07% | 0.0002% |
| Agreement with the threshold | 0.152 | 0.00004 |

`monitor check`: info, "on 1 reference scenes the new model's U-Net water fraction changed by
-1.07%". Two models the promotion gate cannot tell apart disagree completely on this ICEYE scene.
The gate measures Sen1Floods11 (Sentinel-1); canaries are where a model change shows on ICEYE.

**Rollback drill** (`make rollback-drill`, 33 s, throwaway registry):

| Step | Result |
|---|---|
| 1. production v1's checkpoint registered and promoted | champion (no champion yet) |
| 2. the seed-1 model promoted past the gate (`--min-gain -1`) | champion, though worse on the 8 chips per region (IoU 0.5264 vs 0.5429) |
| 3. `registry rollback --reason ...` | v2 -> v1 |
| 4. checks | champion is v1; its checkpoint has v1's bytes; v2 tagged `rolled_back` with the reason; the rollback is a run in `unet-vv-promotion`; a second rollback is refused |

**Release.** v0.3.0 (release run 51429733021): the job image, `sha256:546e5abf…`, is the same
on GHCR and in Artifact Registry; `floodintel --version`, `monitor check`, `registry rollback`
and `cloud map --profile` work in the image pulled from Artifact Registry.

**Airflow.** `make airflow-smoke` with the rebuilt image: the `monitor` task ran in the job
container on a day without scenes and wrote an empty, alert-free report (96 s in all).

## Running it

```bash
make monitor-install                          # the committed profile -> data/, for Airflow
make monitor-profile                          # rebuild it (REFERENCE=...), then review the diff
make monitor-check MAPS=gs://<bucket>/maps    # or a run's report.json; exit 4 on alerts
FLOODINTEL_ALERT_WEBHOOK=https://hooks.slack.com/... floodintel monitor check ...
PROFILE=gs://<project>-floodintel/monitoring/profile.json scripts/gcp_job.sh run --from ... --to ...
floodintel registry rollback --reason "what was seen"    # or --to N
make rollback-drill
```

In Airflow, the `monitor` task reads `data/monitoring/profile.json` (`make monitor-install`);
without it the task is skipped. After a rebuild, upload it to the bucket as well:
`gcloud storage cp monitoring/profile-backfill1.json gs://<project>-floodintel/monitoring/profile.json`. Set `FLOODINTEL_ALERT_WEBHOOK` for the Airflow services to get alerts in a chat.

## Not done here

- **Canaries on a schedule.** The canary check compares whatever reference scenes are mapped
  again; nothing maps them again on its own yet. A monthly cloud run over the backfill's dates
  (cents of spot VM time) would do it, and so would a canary step before promotion.
- **A cloud job with `PROFILE` set.** Release v0.3.0's job image has the commands (checked in
  the pulled image), but no cloud run has used them yet. `gcp_job.sh` passes `--profile` only
  when `PROFILE` is set, because images before v0.3.0 do not know it.
- **The gate rejections.** 12 of 41 reference scenes failed the gate; if the gate changes, the
  profile's pass rate must be rebuilt with it.
- **Anything with labels:** no ground truth for ICEYE scenes exists here.
