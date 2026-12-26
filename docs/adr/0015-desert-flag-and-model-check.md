# ADR 0015: A desert flag, and a model check that knows ICEYE

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

The model of [ADR 0014](0014-stripmap-scenes-for-training.md) (`floodintel-resunet-joint2` below)
could not be tried next to v1 for three reasons: it marks 11% of the dry land in the Namib as
water, it fails the model check `bright_is_land`, and the monitoring profile describes v1's maps.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Deserts | A scene is flagged (`accuracy.desert.flag`) if at least half of its known dry land is "bare / sparse vegetation" in ESA WorldCover. The flag is in the scene's summary, the run report, `status.json` and the status widget | Blanking the water on bare ground: a flood in a desert would be hidden without a word. A rule on the radar image or the model's output: smooth sand and calm sea look alike there, which is the problem itself |
| For which models | All of them. The flag uses only the public map and the scene's outline, so the same scene has the same flag whatever mapped it | Only the new model: v1 marks 21% of the Atacama's dry land, and the threshold 30% of the Namib's |
| Cut-off | Half. In the 12 validation scenes the bare share is 0.97 or more in three and 0.18 or less in nine; in the 27 reference scenes with land, 0.65 or more in five and 0.20 or less in 22 | |
| `bright_is_land` | Still a requirement for the U-Net trained on Sentinel-1; for a network trained on ICEYE, reported only | Dropping it, or skipping the model check for this model: broken models would pass too |
| What replaces it | Two requirements on five real ICEYE chips in the package (0.8 MB): at most 20% of the known land marked, at least 70% of the known sea found | Synthetic land with texture: tried, and neither land nor sea to these networks, so the result says nothing |
| Monitoring | A profile of the model's own, `monitoring/profile-joint2.json`, from the same 41 scenes as v1's | Judging it by v1's profile: every scene would look like drift |
| Naming a model file | `cloud publish-model FILE --name NAME`: its maps are `water_<NAME>.tif`, next to v1's | The file's path as the name |

## Why the failed check was the check's fault, and what it still tells

The check shows the model a scene without any features at -10 dB and expects land. On Sentinel-1
that is right. On ICEYE it is not: of the validation chips with one kind of ground, the 14 that
come nearest to such a scene (brightness varying by less than 0.3 dB between blocks of ~300 m)
are all open water. On real land that is nearly as smooth (under 0.75 dB, 36 chips) the model
marks 1%.

| Model | `dark_is_water` | `bright_is_land` | Real land marked | Real sea found | Result |
|---|---|---|---|---|---|
| v1 | 1.00 | 0.00 | not required | not required | pass |
| ADR 0013 | 1.00 | 1.00 (reported) | 0.0% | 95.8% | pass |
| ADR 0014, `joint2` | 1.00 | 1.00 (reported) | 0.0% | 99.3% | pass |

The tests feed the check networks that mark everything, mark nothing or are inverted, and an
untrained one: all fail.

The check does show a real limit, which stays: **ground without features can be taken for
water.** Deserts are the common case, and are flagged. Forest can be another: 384-pixel cut-outs
of the smoothest bright land in the validation scenes were marked up to 73%, against 13% or less
when the network saw the 512-pixel chips around them.

## The reference scenes, mapped with `joint2`

The 41 scan-mode scenes of 2024-01 to 2026-09, as for v1's profile: 29 mapped, 12 refused by the
calibration gate, none failed. They were mapped on 4 CPU cores outside AWS with the network in
another memory layout (`channels_last`), which is a third faster; on a random 2048 px tile the
probabilities differed by at most 2e-5. As a check, East Java (QW86FH) was mapped again with the
released layout: the same water fraction to all digits, and no monitoring findings.

The 11 scenes of these that are valid or test scenes, so not used for training:

| Scenes | Known water found | Dry land marked | Share of the marked water that is known water |
|---|---|---|---|
| 3 flagged as desert | 79% | 5.4% | **13%** |
| 8 not flagged | 70% | 1.6% | 94% |

That is what the flag is for: in the deserts, seven of eight marked pixels are wrong.

Five of the 29 scenes are flagged: Namib (K7DG7C), Atacama (67Z6P0), EEZBE0, TYFTB0 and EVV1YM.
The last two were training scenes, and little of their land is marked (0.1% and 0.8%); the flag
does not say that a map is wrong, only that its water needs another source.

Outside deserts the most land is marked in EDH9R1 (8.6%), the Strait of Malacca (W22JF3, 7.5%) and
S0UKRH (4.6%). No flag covers those.

## Consequences

- **v1 stays in use** (until [ADR 0016](0016-switch-to-joint2.md)). Nothing here switches models; that is the owner's decision after a trial
  next to v1 ([aws.md](../aws.md)).
- `registry promote` would still refuse this model: it compares on Sen1Floods11 alone, where the
  two are level. Switching needs a rule that counts the ICEYE scores, or a decision by hand.
- Finding *floods* on ICEYE scenes is still not measured.
- `accuracy.VERSION` is 2: a rerun over mapped dates scores the old maps again, to add the flag.
- A scene whose public maps could not be read has no flag, as it has no scores.
