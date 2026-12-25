# data/

Nothing in this folder is committed except this file. Data is downloaded by scripts
(and, from phase 2 on, by pipeline tasks) from public sources:

| Source | Location | Used for |
|---|---|---|
| ICEYE Open SAR Data | `s3://iceye-open-data-catalog` (STAC: `https://iceye-open-data-catalog.s3.amazonaws.com/catalog.json`) | Inference on real X-band SAR scenes |
| ICEYE training chips | cut from the ICEYE archive by `floodintel data iceye-chips` (about 20 minutes, 3 GB) | Permanent-water labels for joint training ([ADR 0013](../docs/adr/0013-joint-training-on-iceye.md)) |
| Sen1Floods11 | `gs://sen1floods11/v1.1` | Hand-labeled flood chips (Sentinel-1) for training and evaluation |
| NOAA National Water Model | `s3://noaa-nwm-pds` | Streamflow forecasts for the predictive phase |
