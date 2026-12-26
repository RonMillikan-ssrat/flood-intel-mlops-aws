# ADR 0014: Stripmap scenes as training data

- **Status:** Accepted; this model is in use on AWS ([ADR 0016](0016-switch-to-joint2.md))
- **Date:** 2026-12-25

## Context

The first jointly trained model ([ADR 0013](0013-joint-training-on-iceye.md)) finds most of the
known water in ICEYE scenes but marks 7% of the known dry land, mostly smooth surfaces: sand,
plains and even vegetation. Few of its 22 training scenes are mostly dry. The open catalog has
no more scan-mode scenes to add, but it has 142 stripmap scenes, which the calibration gate
refuses.

In most of them the gate's reason is a constant that was added to the amplitudes. It can be
measured: speckle's standard deviation is 0.52 times the mean amplitude, so local standard
deviation against local mean is a line that reaches zero at the constant. In the scenes used, that
line's slope is between 0.47 and 0.63, for most between 0.50 and 0.56, with a correlation of 0.99
or more.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Training data | 93 stripmap scenes in all, 8 of them for validation, with the constant removed, and more chips from nine dry scan scenes: 4,368 training chips from 107 scenes (was 1,680 from 22) | Copernicus DEM as an input: water surfaces are flattened in it, so the network would learn permanent water from the DEM and miss floods |
| Validation | 12 scenes instead of 4 | |
| Test scenes | Unchanged. No stripmap scene within about 200 km of one is used | |
| Training length | 14 epochs, each Sen1Floods11 chip four times per epoch, to keep its share near a fifth | |
| Prediction | Average of the image and the image turned by 180 degrees. On validation, dry land marked fell from 5.0% to 4.2% at a cut-off of 0.5 | Averaging over brightness shifts: no fewer false alarms |

## Result

One training run, seed 0, 94 minutes on 4 CPU cores, made with an experiment script. The package's
code gives the same chips and reads the same weights, but `train-joint` was not run on the full
data. Cut-off 0.3, chosen on validation.

Full maps of the five website scenes:

| Scene | Water found: v1 | ADR 0013 | Now | Dry land marked: v1 | ADR 0013 | Now |
|---|---|---|---|---|---|---|
| Sundarbans, TGZMP3 | 19.4% | 66.3% | 58.8% | 0.05% | 3.2% | 1.0% |
| East Java, QW86FH | 3.8% | 78.9% | 84.0% | 0.00% | 0.5% | 0.3% |
| Strait of Malacca, W22JF3 | 0.0% | 99.2% | 94.9% | 0.00% | 14.2% | 7.6% |
| Namib, K7DG7C | 0.0% | 99.9% | 99.8% | 0.31% | 11.2% | 11.1% |
| Atacama, 67Z6P0 | 14.7% | 54.2% | 15.7% | 21.4% | 8.8% | 2.3% |
| **Pooled** | 14% | 74% | 68% | 11% | 7.3% | 3.0% |

Pooled IoU went from 0.62 to 0.63: less false water, bought in part with less water found, mostly
bright open sea off the Sundarbans.

| Other scores | v1 | ADR 0013 | Now |
|---|---|---|---|
| 448 test chips, 7 scenes: water found / dry land marked | 9.8% / 5.5% | 86.1% / 7.5% | 81.8% / 5.8% |
| Validation, 12 scenes: IoU at cut-off 0.5 | not run | 0.54 | 0.81 |
| Sen1Floods11 test (floods): IoU | 0.568 | 0.563 | 0.553 |

The Sen1Floods11 difference to v1 is -0.016 with a 95% interval of -0.062 to +0.021.

## Consequences

- **The Namib did not improve,** and Malacca still has 8%. Validation shows the same limit: 15% in
  the Mauritanian desert (before the averaging). What is left is smooth ground with nothing near
  it that tells it from water.
- `bright_is_land` still fails, for the reason given in ADR 0013. (Settled in
  [ADR 0015](0015-desert-flag-and-model-check.md), which also flags deserts.)
- Mapping costs twice the network time of ADR 0013's model.
- The test chips were scored twice: first with a cut-off of 0.2, chosen on validation scores that
  were wrong (scoring ignored the brightness offset of bright scenes; fixed with this change).
  The cut-off was then chosen again on validation, not on the test scores.
- The test scenes have now been used to judge two models. A third should get new ones.
