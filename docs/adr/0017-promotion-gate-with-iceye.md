# ADR 0017: The promotion gate counts ICEYE scenes

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

The model that maps for the AWS runs, `floodintel-resunet-joint2`, was chosen by hand
([ADR 0016](0016-switch-to-joint2.md)). It is a file in the bucket, not a version in the MLflow
registry, whose champion is still v1. So the registry does not say what runs, and
`registry rollback` cannot undo the switch.

The gate could not judge it: `registry promote` compares models on Sen1Floods11 (Sentinel-1) only.
There the two are level, while on ICEYE scenes v1 misses nearly all water.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| When ICEYE counts | If either model was trained on ICEYE scenes. Two Sentinel-1 models are compared as before | Always: every small retrain would need the ICEYE test chips |
| The rule | The 95% interval of the IoU gain on the ICEYE test scenes is above `--min-gain`, **and** the interval of the change on Sen1Floods11 is above `-0.05` (`--max-flood-loss`) | ICEYE alone: its labels are permanent water, so a loss of flood skill would go unseen. One pooled score: hides which of the two moved |
| Resampling | Whole ICEYE scenes | Chips: those of one scene share its angle, brightness and terrain, so the interval would be far too narrow |
| Missing ICEYE chips | The gate stops with an error | Falling back to Sen1Floods11: quietly the old rule |
| Disagreeing with the gate | `--override REASON`: promotes, and keeps the reason and the gate's own answer on the version and the run. Not past a failed model check | Switching outside the registry, as in ADR 0016. `--min-gain -1`: works, but leaves no reason |
| Models trained elsewhere | `registry import FILE --note`: a version marked `imported`, with the file's SHA-256 | Inventing a training run for it |

## What this means for `joint2`

From the numbers in [ADR 0014](0014-stripmap-scenes-for-training.md), measured before this rule
was written: on Sen1Floods11 its change against v1 is -0.016 with an interval of -0.062 to
+0.021. A loss of 0.05 is therefore **not** ruled out, and the gate is expected to refuse it,
whatever it gains on ICEYE. The limit was not set to let it through: 0.05 is
the loss that [ADR 0013](0013-joint-training-on-iceye.md) already reported as not ruled out, and
about the half-width of the interval that 90 test chips give.

Keeping it in use is then an override, with ADR 0016 as the reason. That is what happened; now the
registry says so.

## Result

Run on 2026-12-29 with the two checkpoints from the bucket, imported as versions 1 and 2 of a new
local registry (the original one was not found):

| Test split | v1 | `joint2` | Change | 95% interval | Gate |
|---|---|---|---|---|---|
| ICEYE, 448 chips of 7 scenes, permanent water: IoU | 0.082 | 0.674 | +0.593 | +0.276 to +0.788 | clears 0 |
| Sen1Floods11, 90 chips, floods: IoU | 0.568 | 0.553 | -0.016 | -0.062 to +0.021 | does not clear -0.05 |

The gate refused `joint2`, as expected. The owner promoted it with an override: the system maps
ICEYE scenes, where v1 finds almost no water, and a loss of flood skill is possible but not shown.
The limit stays at 0.05. Version 2 is champion, tagged `overridden` with the reason.

| Version | Checkpoint SHA-256 |
|---|---|
| 1 (v1) | `33bbdbe6bb4775a2f359bb0dfb2b2222587ad103355715e0ec265be58814816e` |
| 2 (`joint2`) | `d76ec4a36e4e807e62f83764b5b0c86df688d1f97dd1b67d45a5037508354660` |

## Consequences

- The ICEYE test split has 7 scenes. An interval from 7 scenes is rough: it can tell a large gain
  from none, not two similar models apart.
- Once an ICEYE-trained model is champion, every promotion needs the ICEYE chips, also in the
  Airflow and Kubeflow retraining, which train a Sentinel-1 U-Net. Without the chips under
  `data/iceye_chips` their promote step fails, with a message that says what is missing.
- Airflow's daily maps use the champion. After the change they need that model's monitoring profile:
  `make monitor-install PROFILE=monitoring/profile-joint2.json`.
- The test scenes have now been used to judge three times. A new model should get new ones.
- The AWS jobs still take the model from the bucket. The SHA-256 on the version ties the two.

## Steps for the switch

```bash
uv run floodintel registry list          # v1 should be champion here
uv run floodintel data download          # Sen1Floods11, 677 MB; skips what is there
uv run floodintel data iceye-chips --split test   # once: 7 of the 126 scenes
aws s3 cp s3://floodintel-ACCOUNT/models/floodintel-resunet-joint2/model.pt joint2.pt
uv run floodintel registry import joint2.pt --note "joint2, ADR 0014"
uv run floodintel registry promote --dry-run        # the gate's answer; moves nothing
uv run floodintel registry promote --override "In use on AWS since 2026-12-26, ADR 0016"
make monitor-install PROFILE=monitoring/profile-joint2.json
```
