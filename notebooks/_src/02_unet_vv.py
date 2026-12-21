# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · A small U-Net on VV only
#
# *Scientist notebook.* Notebook 01 showed that a single VV threshold tops out at test IoU 0.464
# (label-tuned at -16.75 dB). The errors were spatial: bright, wind-roughened water and dark,
# smooth land. A convolutional model can use the neighbourhood of each pixel (shape, texture,
# context), which a per-pixel threshold cannot.
#
# Constraints I'm working with:
# - **VV only**, because ICEYE scenes are single-polarization VV (notebook 03).
# - **CPU only** (4 cores, no GPU), so the model is small and trained on random crops.
# - **Valid split for model selection** (epoch and probability cut-off), test split touched once at the end.

# %% tags=["parameters"]
DATA_DIR = "../data/sen1floods11"
MODEL_PATH = "../data/models/unet_vv.pt"
FIG_DIR = "../docs/phases/img"
OUT_DIR = "outputs"
BASELINE_JSON = "outputs/01_threshold_results.json"
EPOCHS = 40
CROP = 256  # training crop size (chips are 512x512)
CROPS_PER_CHIP = 2  # random crops drawn from each training chip per epoch
BATCH = 8
BASE_CH = 16  # channels in the first U-Net level (doubles at each of 4 levels)
LR = 2e-3
SEED = 0
MAX_CHIPS = None  # set to a small number for a quick smoke run

# %%
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch import nn

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
torch.set_num_threads(os.cpu_count() or 1)
print("torch", torch.__version__, "threads", torch.get_num_threads())

# %% [markdown]
# ## Load the chips
#
# Notebook 01 downloads Sen1Floods11 into `DATA_DIR`; run it first. Same loading code, VV band only.


# %%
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


def load(row):
    with rasterio.open(f"{DATA_DIR}/S1Hand/{row.s1}") as src:
        vv = src.read(1).astype("float32")
    with rasterio.open(f"{DATA_DIR}/LabelHand/{row.label}") as src:
        lab = src.read(1)
    return vv, lab


data = [load(r) for r in chips.itertuples()]
vv = np.stack([d[0] for d in data])
lab = np.stack([d[1] for d in data]).astype("int8")
valid = (lab >= 0) & np.isfinite(vv)
split = chips.split.to_numpy()
print(chips.split.value_counts().to_dict())
print("VV shape", vv.shape)

# %% [markdown]
# ## Input scaling
#
# The network sees VV in dB, clipped and scaled linearly. The clip range comes from the training
# pixels (0.5th to 99.5th percentile), so a few very bright targets don't set the scale. The same
# function is used on ICEYE in notebook 03, so it is written out explicitly and saved with the model.

# %%
tr_vals = vv[split == "train"][valid[split == "train"]]
DB_LO, DB_HI = (float(x) for x in np.percentile(tr_vals, [0.5, 99.5]))
print(f"clip range: {DB_LO:.2f} .. {DB_HI:.2f} dB")


def scale_db(x, lo=DB_LO, hi=DB_HI):
    """VV dB -> [0, 1]. NaN (no data) becomes 0, i.e. as dark as the darkest pixel."""
    y = (np.clip(x, lo, hi) - lo) / (hi - lo)
    return np.nan_to_num(y, nan=0.0).astype("float32")


X = scale_db(vv)
# target: 1 water, 0 not water; mask: 1 where the label is usable
Y = (lab == 1).astype("float32")
M = valid.astype("float32")

# %% [markdown]
# ## The model
#
# A plain U-Net (Ronneberger et al., 2015): four down-sampling levels, two 3×3 conv + BatchNorm +
# ReLU per block, skip connections, one output logit per pixel. With `BASE_CH = 16` it is about
# 1.9 M parameters, small enough to train on CPU in about an hour.


# %%
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, cin=1, base=16, depth=4):
        super().__init__()
        ch = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList(
            [block(cin, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)]
        )
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))]
        )
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)  # logits; input H, W must be divisible by 2**depth


model = UNet(base=BASE_CH)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")

# %% [markdown]
# ## Training setup
#
# - **Crops and augmentation:** random 256×256 crops with random flips and 90° rotations. Radar
#   has a look direction, so rotations are not strictly physical, but with ~250 chips the extra
#   variety matters more.
# - **Loss:** binary cross-entropy plus soft Dice, both computed only on labelled pixels.
#   Water is ~10% of labelled pixels; Dice keeps the model from settling on "all land".
# - **Model selection:** after each epoch, IoU on the full 512×512 valid chips at cut-off 0.5.
#   The best epoch's weights are kept.

# %%
tr_idx = np.flatnonzero(split == "train")
va_idx = np.flatnonzero(split == "valid")
te_idx = np.flatnonzero(split == "test")


def sample_batch(idx):
    xs, ys, ms = [], [], []
    for i in idx:
        r, c = rng.integers(0, 512 - CROP + 1, size=2)
        sl = (slice(r, r + CROP), slice(c, c + CROP))
        x, y, m = X[i][sl], Y[i][sl], M[i][sl]
        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        aug = [np.rot90(a, k) for a in (x, y, m)]
        if flip:
            aug = [a[:, ::-1] for a in aug]
        xs.append(aug[0])
        ys.append(aug[1])
        ms.append(aug[2])
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a)[:, None]))  # noqa: E731
    return to_t(xs), to_t(ys), to_t(ms)


def loss_fn(logits, y, m):
    bce = (
        F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m
    ).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(logits) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)
    return bce + dice


@torch.no_grad()
def predict(xs, batch=8):
    """Water probability for a stack of scaled chips (N, H, W)."""
    model.eval()
    out = []
    for i in range(0, len(xs), batch):
        t = torch.from_numpy(xs[i : i + batch][:, None])
        out.append(torch.sigmoid(model(t))[:, 0].numpy())
    return np.concatenate(out)


def iou(pred, truth, mask):
    p, t = pred[mask], truth[mask] == 1
    union = np.logical_or(p, t).sum()
    return np.logical_and(p, t).sum() / union if union else np.nan


# %% [markdown]
# ## Train

# %%
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
steps_per_epoch = int(np.ceil(len(tr_idx) * CROPS_PER_CHIP / BATCH))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch)

history, best_iou, best_epoch = [], -1.0, -1
t0 = time.time()
for epoch in range(EPOCHS):
    model.train()
    order = rng.permutation(np.repeat(tr_idx, CROPS_PER_CHIP))
    losses = []
    for s in range(steps_per_epoch):
        xb, yb, mb = sample_batch(order[s * BATCH : (s + 1) * BATCH])
        loss = loss_fn(model(xb), yb, mb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    p_va = predict(X[va_idx])
    va_iou = float(iou(p_va > 0.5, lab[va_idx], valid[va_idx]))
    history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_iou": va_iou})
    if va_iou > best_iou:
        best_iou, best_epoch = va_iou, epoch
        torch.save(model.state_dict(), MODEL_PATH)
    print(
        f"epoch {epoch:2d}  loss {np.mean(losses):.3f}  valid IoU {va_iou:.3f}  ({time.time() - t0:.0f} s)"
    )
train_minutes = (time.time() - t0) / 60
print(f"best valid IoU {best_iou:.3f} at epoch {best_epoch}; {train_minutes:.1f} min total")

# %%
hist = pd.DataFrame(history)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(hist.epoch, hist.train_loss)
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("train loss (BCE + Dice)")
ax[1].plot(hist.epoch, hist.valid_iou, label="U-Net, cut-off 0.5")
ax[1].axvline(best_epoch, ls="--", c="k", label=f"best epoch {best_epoch}")
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("valid IoU")
ax[1].legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_training_curves.png", dpi=80)
plt.show()

# %% [markdown]
# ## Choose the probability cut-off on valid
#
# 0.5 is not necessarily the best cut-off for IoU. I sweep it on the **valid** chips, as notebook 01
# swept the dB threshold on train, so neither method gets to look at test.

# %%
model.load_state_dict(torch.load(MODEL_PATH))
p_va = predict(X[va_idx])
cuts = np.round(np.arange(0.1, 0.91, 0.05), 2)
va_sweep = [float(iou(p_va > c, lab[va_idx], valid[va_idx])) for c in cuts]
CUT = float(cuts[int(np.argmax(va_sweep))])
print("valid IoU by cut-off:", dict(zip(cuts.tolist(), np.round(va_sweep, 3).tolist())))
print("chosen cut-off:", CUT)

# %% [markdown]
# ## Test: U-Net against the threshold baselines

# %%
with open(BASELINE_JSON) as f:
    base = json.load(f)
T_TUNED = base["threshold_tuned_vv_db"]

p_te = predict(X[te_idx])
m_te, l_te = valid[te_idx], lab[te_idx]
pred = {
    "VV < tuned threshold": vv[te_idx] < T_TUNED,
    "U-Net, cut-off 0.5": p_te > 0.5,
    f"U-Net, cut-off {CUT} (valid-tuned)": p_te > CUT,
}
rows = []
for name, pr in pred.items():
    rows.append(
        {
            "method": name,
            "test_iou": float(iou(pr, l_te, m_te)),
            "valid_iou": float(
                iou(
                    vv[va_idx] < T_TUNED
                    if name.startswith("VV")
                    else p_va > (0.5 if "0.5" in name else CUT),
                    lab[va_idx],
                    valid[va_idx],
                )
            ),
        }
    )
summary = pd.DataFrame(rows)
summary.round(3)

# %% [markdown]
# ## How sure is the difference? Bootstrap over test chips
#
# 90 test chips from 11 regions is not much. Pixels inside a chip are strongly correlated, so I
# resample **chips** (with replacement), recompute pooled IoU for both methods on each resample,
# and look at the spread of the difference.

# %%
pred_unet = pred[f"U-Net, cut-off {CUT} (valid-tuned)"]
pred_thr = pred["VV < tuned threshold"]


def counts(pr):
    """Per-chip intersection and union, so a resample is just a sum."""
    t = (l_te == 1) & m_te
    p = pr & m_te
    return (p & t).sum(axis=(1, 2)), (p | t).sum(axis=(1, 2))


iu, uu = counts(pred_unet)
it, ut = counts(pred_thr)
boot_rng = np.random.default_rng(1)
diffs = []
for _ in range(2000):
    s = boot_rng.integers(0, len(te_idx), len(te_idx))
    diffs.append(iu[s].sum() / uu[s].sum() - it[s].sum() / ut[s].sum())
diffs = np.array(diffs)
ci = np.percentile(diffs, [2.5, 97.5])
print(f"IoU(U-Net) - IoU(threshold): {iu.sum() / uu.sum() - it.sum() / ut.sum():+.3f}")
print(
    f"95% bootstrap interval over chips: [{ci[0]:+.3f}, {ci[1]:+.3f}];  P(diff <= 0) = {(diffs <= 0).mean():.3f}"
)

# %% [markdown]
# ## Per region (test)

# %%
rows = []
reg_te = chips.region.to_numpy()[te_idx]
for region in sorted(set(reg_te)):
    r = reg_te == region
    rows.append(
        {
            "region": region,
            "chips": int(r.sum()),
            "water_frac": float((l_te[r] == 1).sum() / max(m_te[r].sum(), 1)),
            "iou_threshold": float(iou(pred_thr[r], l_te[r], m_te[r])),
            "iou_unet": float(iou(pred_unet[r], l_te[r], m_te[r])),
        }
    )
per_region = pd.DataFrame(rows)
per_region["delta"] = per_region.iou_unet - per_region.iou_threshold
per_region.round(3)

# %% [markdown]
# ## Where do the two methods differ?
#
# The four test chips where the U-Net gains most over the threshold, and the two where it loses most.

# %%
chip_iou = lambda pr: np.array([iou(pr[i], l_te[i], m_te[i]) for i in range(len(te_idx))])  # noqa: E731
d = chip_iou(pred_unet) - chip_iou(pred_thr)
has = np.isfinite(d)
order = np.argsort(np.where(has, d, 0))
show = list(order[::-1][:4]) + list(order[:2])
fig, ax = plt.subplots(4, len(show), figsize=(3 * len(show), 12))
for j, k in enumerate(show):
    i = te_idx[k]
    ax[0, j].imshow(vv[i], cmap="gray", vmin=-25, vmax=0)
    ax[0, j].set_title(f"{chips.s1[i].split('_S1Hand')[0]}\nΔIoU {d[k]:+.2f}", fontsize=9)
    ax[1, j].imshow(np.where(m_te[k], l_te[k], np.nan), cmap="Blues", vmin=0, vmax=1)
    ax[2, j].imshow(pred_thr[k], cmap="Blues", vmin=0, vmax=1)
    ax[3, j].imshow(pred_unet[k], cmap="Blues", vmin=0, vmax=1)
for a, t in zip(ax[:, 0], ["VV (dB)", "label", f"VV < {T_TUNED} dB", "U-Net"]):
    a.set_ylabel(t)
for a in ax.flat:
    a.set_xticks([])
    a.set_yticks([])
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_examples.png", dpi=70)
plt.show()

# %% [markdown]
# ## Save results and the model's input contract

# %%
torch.save(
    {
        "state_dict": model.state_dict(),
        "base_ch": BASE_CH,
        "db_lo": DB_LO,
        "db_hi": DB_HI,
        "cut": CUT,
        "best_epoch": best_epoch,
    },
    MODEL_PATH,
)
results = {
    "model": "U-Net, VV only",
    "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
    "epochs": EPOCHS,
    "best_epoch": best_epoch,
    "train_minutes_cpu": train_minutes,
    "input_clip_db": [DB_LO, DB_HI],
    "cut_off": CUT,
    "valid_iou_unet": float(iou(p_va > CUT, lab[va_idx], valid[va_idx])),
    "valid_iou_threshold": float(iou(vv[va_idx] < T_TUNED, lab[va_idx], valid[va_idx])),
    "test_iou_unet": float(iou(pred_unet, l_te, m_te)),
    "test_iou_unet_cut05": float(iou(p_te > 0.5, l_te, m_te)),
    "test_iou_threshold": float(iou(pred_thr, l_te, m_te)),
    "test_iou_diff_ci95": [float(ci[0]), float(ci[1])],
    "n_train": len(tr_idx),
    "n_valid": len(va_idx),
    "n_test": len(te_idx),
    "seed": SEED,
}
with open(f"{OUT_DIR}/02_unet_results.json", "w") as f:
    json.dump(results, f, indent=2)
results

# %% [markdown]
# **Notes to self** (numbers from my run, seed 0, 46.8 min on 4 CPU cores)
#
# | method | valid IoU | test IoU |
# |---|---|---|
# | VV < -16.75 dB (notebook 01) | 0.465 | 0.464 |
# | U-Net, VV only, best epoch 32, cut-off 0.5 | 0.592 | **0.568** |
#
# - +0.104 test IoU over the tuned threshold; 95% chip-bootstrap interval +0.070 to +0.141. Better
#   in all 10 test regions, by +0.03 (Sri Lanka) to +0.30 (Somalia).
# - The valid-tuned cut-off came out at 0.5 (flat between 0.45 and 0.55), so tuning it changed nothing.
# - Gains come from context: speckle-level false positives on dark fields disappear, and water
#   bodies come out as whole shapes. In the examples figure, the two largest losses are a chip with
#   small ponds (Paraguay, edges differ) and one where the U-Net calls more floodplain water than
#   the label does (Nigeria).
# - Valid IoU is noisy from epoch to epoch (one dip to 0.39 at epoch 22). Picking the best epoch on
#   valid is a mild optimistic bias on valid, which is why test is reported separately.
# - One seed only; seed-to-seed spread is not measured.
# - No-data pixels (NaN → scaled 0, the darkest value) are predicted as water. They are masked in
#   every metric here, but any later use has to mask them too (notebook 03 does).
