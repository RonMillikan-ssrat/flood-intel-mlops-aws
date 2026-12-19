# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 · Exploring Sen1Floods11 and a threshold baseline
#
# *Scientist notebook.* Goal: see how separable flood water is in Sentinel-1 VV backscatter,
# and set a simple baseline (Otsu thresholding) that any learned model has to beat.
#
# Data: Sen1Floods11 hand-labeled chips (Bonafilia et al., 2020). Each chip is 512×512 at 10 m.
# - `S1Hand`: band 1 = VV, band 2 = VH, both σ⁰ in dB
# - `LabelHand`: 1 = water, 0 = not water, -1 = no label / cloud
#
# ICEYE only provides VV, so I look at VV first.

# %% tags=["parameters"]
DATA_DIR = "../data/sen1floods11"
MAX_CHIPS = None  # set to a small number for a quick run
FIG_DIR = "../docs/phases/img"
OUT_DIR = "outputs"

# %%
import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from skimage.filters import threshold_otsu

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# %% [markdown]
# ## Download (only what's missing)

# %%
BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
os.makedirs(f"{DATA_DIR}/splits", exist_ok=True)
for split in ["train", "valid", "test"]:
    p = f"{DATA_DIR}/splits/flood_{split}_data.csv"
    if not os.path.exists(p):
        urlretrieve(f"{BASE}/splits/flood_handlabeled/flood_{split}_data.csv", p)


def read_split(split):
    df = pd.read_csv(
        f"{DATA_DIR}/splits/flood_{split}_data.csv", header=None, names=["s1", "label"]
    )
    df["split"] = split
    return df


chips = pd.concat([read_split(s) for s in ["train", "valid", "test"]], ignore_index=True)
chips["region"] = chips.s1.str.split("_").str[0]
if MAX_CHIPS:
    chips = chips.groupby("split").head(MAX_CHIPS).reset_index(drop=True)


def fetch(row):
    for folder, name in [("S1Hand", row.s1), ("LabelHand", row.label)]:
        dst = f"{DATA_DIR}/{folder}/{name}"
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            urlretrieve(f"{BASE}/data/flood_events/HandLabeled/{folder}/{name}", dst)


with ThreadPoolExecutor(16) as ex:
    list(ex.map(fetch, chips.itertuples()))

print(chips.split.value_counts())
print(chips.region.value_counts())

# %% [markdown]
# ## Load everything into memory (it's small: ~430 chips)


# %%
def load(row):
    with rasterio.open(f"{DATA_DIR}/S1Hand/{row.s1}") as src:
        s1 = src.read().astype("float32")
    with rasterio.open(f"{DATA_DIR}/LabelHand/{row.label}") as src:
        lab = src.read(1)
    return s1, lab


data = [load(r) for r in chips.itertuples()]
vv = np.stack([d[0][0] for d in data])
vh = np.stack([d[0][1] for d in data])
lab = np.stack([d[1] for d in data])
print(vv.shape, lab.shape)
print("NaNs in VV:", np.isnan(vv).mean())
print("label fractions:", {v: round(float((lab == v).mean()), 3) for v in (-1, 0, 1)})

# %% [markdown]
# ## What does it look like?

# %%
idx = chips.index[chips.split == "train"][:4]
fig, ax = plt.subplots(3, 4, figsize=(14, 10))
for j, i in enumerate(idx):
    ax[0, j].imshow(vv[i], cmap="gray", vmin=-25, vmax=0)
    ax[0, j].set_title(chips.s1[i].replace("_S1Hand.tif", ""))
    ax[1, j].imshow(vh[i], cmap="gray", vmin=-30, vmax=-5)
    ax[2, j].imshow(lab[i], cmap="Blues", vmin=-1, vmax=1)
for a, t in zip(ax[:, 0], ["VV (dB)", "VH (dB)", "label"]):
    a.set_ylabel(t)
for a in ax.flat:
    a.set_xticks([])
    a.set_yticks([])
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_examples.png", dpi=80)
plt.show()

# %% [markdown]
# ## Is water separable in VV?
#
# Calm water is a specular reflector, so it should be dark (low σ⁰).

# %%
valid = (lab >= 0) & np.isfinite(vv)
w = vv[valid & (lab == 1)]
nw = vv[valid & (lab == 0)]
plt.figure(figsize=(8, 4))
plt.hist(nw, bins=200, range=(-40, 10), density=True, alpha=0.6, label="not water")
plt.hist(w, bins=200, range=(-40, 10), density=True, alpha=0.6, label="water")
plt.xlabel("VV σ⁰ (dB)")
plt.legend()
plt.title("Sen1Floods11 VV backscatter by label")
plt.savefig(f"{FIG_DIR}/01_vv_histogram.png", dpi=80)
plt.show()
print(f"water median {np.median(w):.1f} dB, not-water median {np.median(nw):.1f} dB")

# %% [markdown]
# Mostly separable, with overlap: water on the bright side (wind, vegetation sticking out of water)
# and land on the dark side (smooth fields, sand, radar shadow).
#
# ## Baseline 1: one global Otsu threshold, fitted on the training chips

# %%
train = (chips.split == "train").to_numpy()
test = (chips.split == "test").to_numpy()

tr_vals = vv[train][valid[train]]
# clip so a few extreme pixels don't drive the histogram
T_GLOBAL = float(threshold_otsu(np.clip(tr_vals, -40, 10)))
print("global Otsu threshold (VV dB):", round(T_GLOBAL, 2))


def iou(pred, truth, mask):
    p = pred[mask]
    t = truth[mask] == 1
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    return inter / union if union else np.nan


m = valid[test]
pred_global = vv[test] < T_GLOBAL
print("test IoU (global Otsu):", round(iou(pred_global, lab[test], m), 3))

# %% [markdown]
# ## Baseline 2: Otsu per chip
#
# This adapts to each scene, but breaks when a chip has almost no water (Otsu always splits
# the histogram into two classes, even when there is only one).


# %%
def otsu_chip(x):
    v = x[np.isfinite(x)]
    if v.size == 0:
        return np.zeros_like(x, dtype=bool)
    return x < threshold_otsu(np.clip(v, -40, 10))


pred_chip = np.stack([otsu_chip(x) for x in vv[test]])
print("test IoU (per-chip Otsu):", round(iou(pred_chip, lab[test], m), 3))

# %% [markdown]
# ## Baseline 3: tune the threshold against the labels
#
# The water histogram is bimodal: calm water near -21 dB, and a second group near -12 dB that
# overlaps land. Otsu lands in that overlap. Since we have labels, pick the threshold that maximizes
# IoU on the *training* chips, then report it on test.

# %%
sweep = np.arange(-25.0, -8.0, 0.25)
mtr = valid[train]
train_iou = [iou(vv[train] < t, lab[train], mtr) for t in sweep]
T_TUNED = float(sweep[int(np.nanargmax(train_iou))])
pred_tuned = vv[test] < T_TUNED

plt.figure(figsize=(7, 3.5))
plt.plot(sweep, train_iou)
plt.axvline(T_TUNED, ls="--", c="k", label=f"tuned {T_TUNED:.2f} dB")
plt.axvline(T_GLOBAL, ls=":", c="r", label=f"Otsu {T_GLOBAL:.2f} dB")
plt.xlabel("VV threshold (dB)")
plt.ylabel("train IoU")
plt.legend()
plt.savefig(f"{FIG_DIR}/01_threshold_sweep.png", dpi=80)
plt.show()
print("tuned threshold:", T_TUNED, " test IoU:", round(iou(pred_tuned, lab[test], m), 3))

# %% [markdown]
# ## Per-region results

# %%
rows = []
for region in sorted(chips.region[test].unique()):
    r = (chips.region[test] == region).to_numpy()
    rows.append(
        {
            "region": region,
            "chips": int(r.sum()),
            "water_frac": float((lab[test][r] == 1).sum() / max(m[r].sum(), 1)),
            "iou_global": float(iou(pred_global[r], lab[test][r], m[r])),
            "iou_per_chip": float(iou(pred_chip[r], lab[test][r], m[r])),
            "iou_tuned": float(iou(pred_tuned[r], lab[test][r], m[r])),
        }
    )
per_region = pd.DataFrame(rows)
per_region.round(3)

# %% [markdown]
# ## Save results for later comparison

# %%
results = {
    "threshold_vv_db": T_GLOBAL,
    "test_iou_global_otsu": float(iou(pred_global, lab[test], m)),
    "test_iou_per_chip_otsu": float(iou(pred_chip, lab[test], m)),
    "threshold_tuned_vv_db": T_TUNED,
    "test_iou_tuned": float(iou(pred_tuned, lab[test], m)),
    "n_train": int(train.sum()),
    "n_test": int(test.sum()),
}
with open(f"{OUT_DIR}/01_threshold_results.json", "w") as f:
    json.dump(results, f, indent=2)
results

# %% [markdown]
# **Notes to self**
# - Unsupervised Otsu is biased by class imbalance (only ~9% of labeled pixels are water) and
#   by the bimodal water distribution. Per-chip Otsu is worse still on chips with little water.
# - A label-tuned VV threshold is the baseline to beat (see `outputs/01_threshold_results.json`).
# - Failures concentrate where water is bright (wind, flooded vegetation) or land is dark.
# - Next: a small U-Net on VV only, to see how much spatial context helps.
