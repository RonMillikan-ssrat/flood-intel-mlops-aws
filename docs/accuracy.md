# Accuracy of the ICEYE water maps

There are no flood labels for ICEYE scenes, but most scenes contain rivers, lakes or sea whose
position is known. `floodintel cloud map` compares each map with that permanent water
(`src/floodintel/accuracy.py`), and so does `floodintel accuracy MAP...` for finished maps.

## Definitions

| Label | Where |
|---|---|
| Known water | ESA WorldCover 2021 says water, or has no land cover (open sea), **and** JRC Global Surface Water saw water in at least 50% of observations, or has no data (far offshore) |
| Known dry land | WorldCover says any other class **and** JRC never saw water |
| Not scored | Everything else: seasonal water, the two maps disagreeing, layover |

| Score | Meaning |
|---|---|
| `recall` | Share of known water the map marks |
| `false_water_rate` | Share of known dry land the map marks as water |
| `precision`, `iou` | As usual; both also depend on how much water the scene has, so compare them only on the same scenes |
| `desert.flag`, `desert.bare_frac` | Whether at least half of the known dry land is bare ground in WorldCover ("bare / sparse vegetation"), and how much is. **In a flagged scene, do not rely on water the map marks**: smooth sand looks like water to a radar ([ADR 0015](adr/0015-desert-flag-and-model-check.md)). `null` for open sea |
| `water_km2`, `land_km2`, `scored_frac` | What the scores rest on. Below 1 km² of water (or land) its scores are `null` |

Pooled scores add the scenes' areas first, so one large scene can dominate: read the scenes'
own scores too. `accuracy.VERSION` goes up if a definition changes or something is added, and a
rerun then scores again. Version 2 added the desert flag; the scores are those of version 1.

## What the scores do not say

- **They cover permanent water, not floods.** Real flood water on dry land counts as wrongly
  marked.
- Water that has moved since 2021 counts against the map.
- A failed download of a public map leaves `accuracy.error` in the scene's summary; the map is
  kept, and a rerun over the same dates tries again.

## Terrain

A GRD's control points all lie at one height. Ground above it appears nearer the sensor by
dh / tan(incidence), which in the Atacama scene is kilometres. Labels are looked up at each
pixel's true position, from the Copernicus DEM plus the EGM96 geoid
(`data/egm96_1deg.npz`: GeographicLib's 15-minute grid at every degree, rounded to 1 m; the
error is up to 3 m in the four scenes checked, which is about 10 m on the ground).

Checked by moving each map against its labels, in steps of 48 to 200 m, and looking for the best
match (the threshold's water, near known water):

| Scene | Best match without correction | With correction |
|---|---|---|
| East Java (QW86FH) | no offset | no offset |
| Atacama (67Z6P0) | none within 600 m | 96 m in range, 48 m along track |

## Results of model v1

The six maps in the AWS bucket on 2026-12-24:

| Scene | Known water, km² | U-Net: water found | U-Net: dry land marked | Threshold: water found | Threshold: dry land marked |
|---|---|---|---|---|---|
| Sundarbans, TGZMP3 | 30,962 | 19.4% | 0.05% | 9.6% | 0.46% |
| Lake Victoria, KXZ4Q1 | 52,093 | 1.7% | 0.01% | 1.0% | 0.55% |
| Strait of Malacca, W22JF3 | 8,025 | 0.0% | 0.00% | 1.0% | 0.06% |
| East Java, QW86FH | 3,491 | 3.8% | 0.00% | 18.9% | 0.36% |
| Namib, K7DG7C | 686 | 0.0% | 0.31% | 0.3% | 29.6% |
| Atacama, 67Z6P0 | 224 | 14.7% | 21.4% | 7.4% | 7.8% |
| **Pooled** | 95,481 | 7.4% | 10.1% | 4.5% | 6.7% |

Scoring took 10 to 64 s a scene and up to 4.2 GB of memory (three at a time on 4 cores).

A model trained on ICEYE scenes as well is compared with v1 on five of these
scenes in [ADR 0013](adr/0013-joint-training-on-iceye.md), and its successor in
[ADR 0014](adr/0014-stripmap-scenes-for-training.md). That one is scored on the monitoring
reference's scenes in [ADR 0015](adr/0015-desert-flag-and-model-check.md), and has mapped for the
AWS runs instead of v1 since 2026-12-26 ([ADR 0016](adr/0016-switch-to-joint2.md)).

## Sources

| Data | Use | Licence |
|---|---|---|
| [ESA WorldCover 2021 v200](https://esa-worldcover.org) | Water and land | CC BY 4.0 |
| [JRC Global Surface Water 2021](https://global-surface-water.appspot.com) | How often water was seen | Free with attribution: source EC JRC/Google |
| [Copernicus DEM GLO-90](https://registry.opendata.aws/copernicus-dem/) | Height | Free with attribution |
| [EGM96, from GeographicLib](https://geographiclib.sourceforge.io/C++/doc/geoid.html) | Sea level against the ellipsoid | Public domain |
