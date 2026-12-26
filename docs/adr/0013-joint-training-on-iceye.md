# ADR 0013: Train on Sentinel-1 and ICEYE together

- **Status:** Proposed; training data and length changed by [ADR 0014](0014-stripmap-scenes-for-training.md)
- **Date:** 2026-12-25

## Context

Model v1 learned from Sentinel-1 chips only. Scored against public maps of permanent water
([accuracy](../accuracy.md)), it finds 7% of the known water in ICEYE scenes and marks 10% of
the known dry land. Its rule is "dark is water", which ICEYE's scan-mode scenes break: at their
steep viewing angles (9-34 degrees, against 29-46 for Sentinel-1) the sea is often brighter than
the land, their brightness is not comparable between scenes, and dry sand is as dark as water.
No shift in brightness fixed all scenes.

There are no flood labels for ICEYE. There are public maps of permanent water, and since the
accuracy check they can be laid on a scene correctly, terrain included.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Labels on ICEYE | Known water and known dry land as `accuracy.Reference` defines them, so training and judging agree; everything else is left out of the loss | Labels by hand: better, and the only way to get flood labels, but none exist |
| Flood skill | Sen1Floods11 stays in the training set, each chip twice per epoch, and its test split is scored next to ICEYE's | ICEYE alone: permanent water only, nothing would say whether flood skill was lost |
| Chips | A fixed list in the package (`data/iceye_chips.csv`): 2,320 chips of 512x512 pixels from 33 scenes, cut remotely | Drawing them at training time: another set each time the catalog grows |
| Splits | By region. Test (7 scenes) holds the five scenes on the website and the two that overlap one of them; 4 scenes for validation, 22 for training | Random chips: neighbours of training chips would be in the test set |
| Scenes the gate refuses | Nine are used for training only, moved into the accepted brightness range. They add regions, which is what is scarce | Accepted scenes only: 13 regions |
| Network | `ResUNet`: U-Net with an ImageNet ResNet-18 encoder on 24 m averages, thin branches at 12 m (12.7 M parameters) | The U-Net of v1 on the same data: learned poorly in partial runs |
| Viewing angle as an input | No. In a paired run it did not help: mean ICEYE validation IoU over epochs 12 to 16 was 0.56 with it and 0.60 without, less than the swings between epochs | |
| Brightness | Random offset (3 dB) and trend along range (1.5 dB) on ICEYE chips | One correction by angle: did not fix all scenes |
| Tile margin when mapping | 512 pixels for this network (`min_pad`), whatever `pad` says | The configured 64: up to 13% of the pixels along tile edges changed class, visible as square edges. 512 brings that down to the level inside tiles (0.1%) for about three times the network time |
| Which weights are kept | The running average at the end | The best epoch: with four validation scenes, mostly luck |

## Result

One training run, seed 0, about an hour on 4 CPU cores with AMX. It was made with the experiment
script this code was written from, not with `floodintel train-joint`, which has only had a short
trial run on real data. `evaluate-iceye` reproduces the chip scores below from the checkpoint. The cut-off (0.25) was chosen
on the validation splits.

Full maps of the five website scenes, none of them used for training or validation, scored with
`floodintel accuracy`:

| Scene | Water found: v1 | Water found: new | Dry land marked: v1 | Dry land marked: new |
|---|---|---|---|---|
| Sundarbans, TGZMP3 | 19.4% | 66.3% | 0.05% | 3.2% |
| East Java, QW86FH | 3.8% | 78.9% | 0.00% | 0.5% |
| Strait of Malacca, W22JF3 | 0.0% | 99.2% | 0.00% | 14.2% |
| Namib, K7DG7C | 0.0% | 99.9% | 0.31% | 11.2% |
| Atacama, 67Z6P0 | 14.7% | 54.2% | 21.4% | 8.8% |
| **Pooled** | 14% | 74% | 11% | 7% |

On the 448 test chips (all seven scenes): water found 9.8% to 86.1%, dry land marked 5.5% to
7.6%, IoU 0.08 to 0.68.

On Sen1Floods11's 90 test chips, floods included: IoU 0.563 against v1's 0.568, difference
-0.005 with a 95% interval of -0.050 to +0.034. No loss of flood skill is visible, and a loss of
up to 0.05 is not ruled out.

**What is not solved: dry land marked as water.** It rose in four of the five scenes, to 11-14%
in Namib and around the Strait of Malacca. Atacama improved but stays at 9%. In a
desert nearly everything marked is still wrong: Atacama's precision is 2%.

## Consequences

- **The scores are for permanent water.** Flood water on ICEYE is still not measured.
- **The model check `bright_is_land` fails for this model, and `registry promote` would refuse
  it.** The check maps featureless speckle at -10 dB and expects land. On ICEYE a featureless
  bright surface usually is the sea, so the expectation is wrong for this model; the check is
  left as it is until that is decided. (Decided in [ADR 0015](0015-desert-flag-and-model-check.md).)
- `registry promote` also compares on Sen1Floods11 alone, where the two models are level. Its
  rule has to include the ICEYE scores before it can judge a model like this one.
- Checkpoints of the new network have format 2. Images up to 0.4.0 cannot read them.
- The monitoring profile describes v1's maps; a new one is needed with a new model.
- ImageNet weights (45 MB) are downloaded for training, checked by hash. Mapping needs nothing new.
- The test scenes have been looked at once. The more often models are chosen by them, the less
  they say.
