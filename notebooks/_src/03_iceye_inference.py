# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 03 · Applying the VV models to ICEYE scenes
#
# *Scientist notebook.* The U-Net from notebook 02 and the -16.75 dB threshold from notebook 01
# were fitted on Sentinel-1 (C-band). Here I run them on ICEYE X-band scenes from the open catalog.
#
# **What this is, and what it is not.** The open ICEYE STAC items carry no flood or event tags, and
# none of the scene dates I checked match six well-known floods (Valencia 2024, Rio Grande do Sul 2024,
# Emilia-Romagna 2023, Derna 2023, Storm Boris 2024, Pakistan 2022). There are also no labels. So this
# is **open-water mapping on scenes with a lot of water, not flood mapping**, and there is no accuracy
# number at the end. What I can measure:
# - whether the scenes can be calibrated to σ⁰ in dB from the metadata, as the models expect;
# - how far the ICEYE backscatter distribution is from the Sentinel-1 training data (domain shift);
# - how the two methods agree with each other, and how sensitive both are to the calibration level
#   and to incidence angle.

# %% tags=["parameters"]
ICEYE_DIR = "../data/iceye"
S1_DIR = "../data/sen1floods11"
MODEL_PATH = "../data/models/unet_vv.pt"
BASELINE_JSON = "outputs/01_threshold_results.json"
FIG_DIR = "../docs/phases/img"
OUT_DIR = "outputs"
CATALOG = "https://iceye-open-data-catalog.s3.amazonaws.com"
CANDIDATES = [
    "2026/09/ICEYE_WHB8JZ_20260922T171146Z_10548614_X47_SM",  # Assam, stripmap
    "2026/08/ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW",  # Bangladesh coast, scan-wide
    "2026/08/ICEYE_W4G6XX_20260828T204137Z_10406432_X38_SM",  # Irrawaddy delta, stripmap
    "2024/10/ICEYE_TUG9WS_20241001T040947Z_4271787_X2_SC",  # Nepal Terai, scan
]
SCENES = [
    "ICEYE_TGZMP3_20260827T233008Z_10401436_X63_SCW",
    "ICEYE_TUG9WS_20241001T040947Z_4271787_X2_SC",
]
TARGET_M = 10.0  # aim for roughly Sentinel-1 GRD pixel spacing
TARGET_LOOKS = 4  # Sentinel-1 IW GRD has roughly 4-5 equivalent looks
TILE = 1024  # U-Net inference tile (pixels)
PAD = 32  # overlap on each side of a tile, discarded after prediction
SMOKE_CROP = (
    None  # e.g. 4096: keep only the central N x N pixels of each scene, for a quick test run
)

# %%
import itertools
import json
import os
from io import BytesIO
from urllib.request import urlopen, urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
from torch import nn

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ICEYE_DIR, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 1)


def get_json(url):
    with urlopen(url) as r:
        return json.load(r)


# %% [markdown]
# ## Choosing scenes
#
# Four candidates with a lot of visible open water. For each I fetch the STAC item, the thumbnail
# (`graphic` asset), and three 1024×1024 windows of full-resolution GRD pixels (COG range reads,
# no full download) to check the pixel values before committing to a scene.
#
# The calibration I apply, from ICEYE's product documentation, is **σ⁰ = calibration_factor · DN²**,
# with DN the GRD pixel value (linear amplitude) and `calibration_factor` from the metadata.
# Two checks per scene:
# - **1st percentile / median of DN.** For single-look amplitude over a uniform area, speckle makes
#   DN Rayleigh-distributed, where this ratio is about 0.12. Real scenes mix land and water, so
#   lower is fine; a ratio near 1 means the DN has an offset and is not plain amplitude.
# - **Median σ⁰ in dB.** Land at X-band, 20–35° incidence, is typically around -12 to -5 dB.
#   Values far above that mean the calibration does not do what I think.

# %%
items = {}
rows = []
for path in CANDIDATES:
    name = path.split("/")[-1]
    item = get_json(f"{CATALOG}/stac-items/{path}.json")
    items[name] = item
    grd_url = item["assets"]["grd-cog"]["href"]
    with rasterio.open(f"/vsicurl/{grd_url}") as src:
        meta = json.loads(src.tags()["ICEYE_PROPERTIES"])
        cf = meta["iceye:calibration_factor"]
        dn = np.concatenate(
            [
                src.read(
                    1,
                    window=Window(
                        int(src.width * fx) - 512, int(src.height * fy) - 512, 1024, 1024
                    ),
                ).ravel()
                for fx, fy in [(0.25, 0.5), (0.5, 0.5), (0.75, 0.5)]
            ]
        ).astype("float64")
    dn = dn[dn > 0]
    rows.append(
        {
            "scene": name,
            "mode": meta["sar:instrument_mode"],
            "date": item["properties"]["datetime"][:10],
            "processor": meta["processing:software"]["processor"],
            "spacing_m": f"{meta['sar:pixel_spacing_range']:.1f} x {meta['sar:pixel_spacing_azimuth']:.1f}",
            "incidence_deg": f"{meta['iceye:incidence_angle_near']:.0f}-{meta['iceye:incidence_angle_far']:.0f}",
            "calibration_factor": cf,
            "dn_p1_over_median": np.percentile(dn, 1) / np.median(dn),
            "median_sigma0_db": 10 * np.log10(cf * np.median(dn) ** 2),
        }
    )
candidates = pd.DataFrame(rows)
candidates.round(3)

# %%
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for a, (name, item) in zip(ax, items.items()):
    with urlopen(item["assets"]["graphic"]["href"]) as r:
        a.imshow(plt.imread(BytesIO(r.read())), cmap="gray")
    a.set_title(
        f"{name[6:12]} {item['properties']['sar:instrument_mode']} {item['properties']['datetime'][:10]}",
        fontsize=9,
    )
    a.axis("off")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_candidates.png", dpi=60)
plt.show()

# %% [markdown]
# **Reading the table** (values from my run; re-running reproduces them):
# - The two **stripmap** GRDs (Assam, Irrawaddy) have DN whose 1st percentile is ~95% of the median:
#   every pixel sits on a floor of ~3,300–3,500. That is not speckled amplitude, and σ⁰ = CF·DN² gives
#   about +10 dB everywhere, including rivers. The metadata (`amplitude_mapping: clip, scale 1,
#   exponent 1`) does not describe an offset, so I would be guessing the encoding. **Excluded.**
# - **Bangladesh coast (scan-wide, processor 1.18.1):** Rayleigh-like DN (ratio 0.11) and a median
#   single-look σ⁰ of -6.9 dB in the sample windows, which is plausible. **Main scene.**
# - **Nepal Terai (scan, processor 1.17.5):** DN looks like amplitude, but the calibration factor is
#   ~34× (15 dB) larger than the Bangladesh one for similar DN, and the median σ⁰ comes out around
#   +1 dB. ICEYE's documentation has stated that scan products are not calibrated in some processor
#   versions. **Kept as a second scene, to show what an uncalibrated input does to both methods.**

# %% [markdown]
# ## Download, calibrate, multilook
#
# Steps, per scene:
# 1. Download the GRD COG once (≈0.9–1.3 GB each, kept under `data/`, not committed).
# 2. DN → linear σ⁰ = CF · DN². DN = 0 is treated as no data.
# 3. **Average in power, not in dB or amplitude.** Averaging amplitude and then squaring biases σ⁰
#    low (by ~1 dB for single-look data), so I square first.
#    - Block-average by an integer factor f ≈ TARGET_M / spacing (6 m → f = 2 → 12 m; 12 m → f = 1).
#    - These GRDs are single-look; Sentinel-1 GRD has ~4–5 looks, and both models were trained on
#      that speckle level. If f² < TARGET_LOOKS, a b×b moving average (b = 2) brings it to ~4 looks
#      without changing the pixel grid.
# 4. σ⁰ → dB.
#
# **Uncertainty in the formula itself.** I could not reach ICEYE's documentation from this
# environment; the formula above is how search-result excerpts of it read. Older ICEYE material
# (as I remember it, unverified) defines CF·DN² as β⁰ instead, with σ⁰ = β⁰·sin θ. The two differ by
# 10·log10(sin θ): -5.6 dB at 16°, -2.5 dB at 34°. The calibration-sensitivity section below shows
# what an error of that size does to the result.
#
# Everything stays in the GRD's own (ground-range, azimuth) grid: no reprojection, so no
# interpolation of speckle. Rows are range for these products (`orientation: shadows-down`;
# `extent_range / pixel_spacing_range` equals the row count), which I check below.


# %%
def download(item):
    name = item["id"]
    dst = f"{ICEYE_DIR}/{name}_GRD.tif"
    if not os.path.exists(dst):
        urlretrieve(item["assets"]["grd-cog"]["href"], dst + ".part")
        os.replace(dst + ".part", dst)
    return dst


def calibrated_db(path):
    with rasterio.open(path) as src:
        meta = json.loads(src.tags()["ICEYE_PROPERTIES"])
        sp = meta["sar:pixel_spacing_range"]
        assert abs(src.height - meta["iceye:extent_range"] / sp) < 2, "rows are not range"
        f = max(1, round(TARGET_M / sp))
        b = 1 if f * f >= TARGET_LOOKS else round(np.sqrt(TARGET_LOOKS / (f * f)))
        cf = meta["iceye:calibration_factor"]
        H, W = src.height // f, src.width // f
        out = np.empty((H, W), "float32")
        strip = 512 * f
        for r0 in range(0, H * f, strip):
            dn = src.read(1, window=Window(0, r0, W * f, min(strip, H * f - r0))).astype("float32")
            p = np.where(dn > 0, cf * dn * dn, np.nan)
            h = p.shape[0] // f
            out[r0 // f : r0 // f + h] = p[: h * f].reshape(h, f, W, f).mean(axis=(1, 3))
    if b > 1:
        # moving average that ignores NaN (average values and valid-pixel count separately),
        # done in row strips with a margin so the whole scene never needs several float copies
        filt = np.empty_like(out)
        for a in range(0, H, 2048):
            lo, hi = max(a - b, 0), min(a + 2048 + b, H)
            x = out[lo:hi]
            ok = np.isfinite(x)
            num = uniform_filter(np.where(ok, x, 0), b)
            den = uniform_filter(ok.astype("float32"), b)
            y = np.where(ok, num / np.maximum(den, 1e-6), np.nan)
            filt[a : min(a + 2048, H)] = y[a - lo : a - lo + min(2048, H - a)]
        out = filt
    np.log10(out, out=out)
    out *= 10
    db = out
    # incidence angle per output row (polynomial in input range-pixel index, from the metadata)
    rows_in = np.arange(H) * f + (f - 1) / 2
    inc = np.polynomial.polynomial.polyval(rows_in, meta["iceye:incidence_angle_coeffs"])
    info = {"spacing_m": sp * f, "block": f, "boxcar": b, "looks_approx": f * f * b * b, "cf": cf}
    return db, inc, info, meta


scenes = {}
for name in SCENES:
    path = download(items[name])
    db, inc, info, meta = calibrated_db(path)
    if SMOKE_CROP:
        r0, c0 = (
            max(db.shape[0] // 2 - SMOKE_CROP // 2, 0),
            max(db.shape[1] // 2 - SMOKE_CROP // 2, 0),
        )
        db, inc = db[r0 : r0 + SMOKE_CROP, c0 : c0 + SMOKE_CROP], inc[r0 : r0 + SMOKE_CROP]
    scenes[name] = {"db": db, "inc": inc, "info": info, "meta": meta}
    print(
        name,
        db.shape,
        info,
        f"incidence {inc[0]:.1f}..{inc[-1]:.1f} deg (metadata {meta['iceye:incidence_angle_near']:.1f}..{meta['iceye:incidence_angle_far']:.1f})",
    )

# %% [markdown]
# ## Domain shift: ICEYE σ⁰ against the Sentinel-1 training pixels
#
# Same axis, same dB units. Differences come from wavelength (X-band at 3.1 cm vs C-band at 5.6 cm:
# more sensitive to small surface roughness, so wind-ruffled water and crops look brighter),
# incidence-angle range (Sentinel-1 IW: 29–46°; these scenes go down to 16°, where water returns more
# energy), and calibration.

# %%
s1 = []
for fn in pd.read_csv(f"{S1_DIR}/splits/flood_train_data.csv", header=None)[0]:
    with rasterio.open(f"{S1_DIR}/S1Hand/{fn}") as src:
        s1.append(src.read(1)[::4, ::4].ravel())
s1 = np.concatenate(s1)
s1 = s1[np.isfinite(s1)]

with open(BASELINE_JSON) as f:
    T_DB = json.load(f)["threshold_tuned_vv_db"]

plt.figure(figsize=(9, 4))
bins = np.linspace(-35, 15, 201)
plt.hist(
    s1, bins=bins, density=True, histtype="step", lw=2, label="Sentinel-1 train chips (C-band)"
)
for name, s in scenes.items():
    v = s["db"][::7, ::7]
    plt.hist(
        v[np.isfinite(v)],
        bins=bins,
        density=True,
        histtype="step",
        label=f"ICEYE {name[6:12]} {s['meta']['sar:instrument_mode']}",
    )
plt.axvline(T_DB, c="k", ls="--", label=f"threshold {T_DB} dB")
plt.xlabel("VV σ⁰ (dB)")
plt.legend(fontsize=8)
plt.savefig(f"{FIG_DIR}/03_domain_shift_histogram.png", dpi=80)
plt.show()

shift = pd.DataFrame(
    [{"data": "Sentinel-1 train", **{f"p{q}": np.percentile(s1, q) for q in (5, 25, 50, 75, 95)}}]
    + [
        {
            "data": n[6:12],
            **{f"p{q}": np.nanpercentile(s["db"][::7, ::7], q) for q in (5, 25, 50, 75, 95)},
        }
        for n, s in scenes.items()
    ]
)
shift.round(1)

# %% [markdown]
# ## Load the U-Net and run both methods
#
# Inference is tiled: 1024×1024 tiles with 32 pixels of overlap on each side, so every kept pixel
# had context on all sides. Input scaling is exactly the one saved with the model in notebook 02.

# %%
ckpt = torch.load(MODEL_PATH)


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):  # same definition as notebook 02 (phase 2 moves it into the package)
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
        return self.head(x)


model = UNet(base=ckpt["base_ch"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
DB_LO, DB_HI, CUT = ckpt["db_lo"], ckpt["db_hi"], ckpt["cut"]
print(f"input clip {DB_LO:.2f}..{DB_HI:.2f} dB, cut-off {CUT}")


def scale_db(x):
    y = (np.clip(x, DB_LO, DB_HI) - DB_LO) / (DB_HI - DB_LO)
    return np.nan_to_num(y, nan=0.0).astype("float32")


@torch.no_grad()
def unet_prob(db):
    """Water probability (uint8, 0-255) for a whole scene, tile by tile."""
    H, W = db.shape
    out = np.zeros((H, W), "uint8")
    for r in range(0, H, TILE):
        for c in range(0, W, TILE):
            r0, c0 = max(r - PAD, 0), max(c - PAD, 0)
            r1, c1 = min(r + TILE + PAD, H), min(c + TILE + PAD, W)
            x = scale_db(db[r0:r1, c0:c1])
            h, w = x.shape
            ph, pw = (-h) % 16, (-w) % 16  # U-Net needs multiples of 2**4
            x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
            p = torch.sigmoid(model(torch.from_numpy(x)[None, None]))[0, 0, :h, :w].numpy()
            keep = p[r - r0 : r - r0 + min(TILE, H - r), c - c0 : c - c0 + min(TILE, W - c)]
            out[r : r + keep.shape[0], c : c + keep.shape[1]] = np.round(keep * 255)
    return out


for s in scenes.values():
    s["prob"] = unet_prob(s["db"])
    s["ok"] = np.isfinite(s["db"])
    s["unet"] = (s["prob"] > CUT * 255) & s["ok"]
    s["thr"] = (s["db"] < T_DB) & s["ok"]

# %% [markdown]
# ## How much water does each method find, and do they agree?
#
# No labels, so "agreement IoU" is IoU of one mask against the other: how similar the two answers are,
# not how right either one is.

# %%
rows = []
for name, s in scenes.items():
    ok, u, t = s["ok"], s["unet"], s["thr"]
    rows.append(
        {
            "scene": name[6:12],
            "pixels_M": ok.sum() / 1e6,
            "water_frac_threshold": t.sum() / ok.sum(),
            "water_frac_unet": u.sum() / ok.sum(),
            "agreement_iou": (u & t).sum() / max((u | t).sum(), 1),
            "unet_only_frac": (u & ~t).sum() / ok.sum(),
            "threshold_only_frac": (t & ~u).sum() / ok.sum(),
        }
    )
agreement = pd.DataFrame(rows)
agreement.round(3)

# %% [markdown]
# ## Look at it
#
# Whole scene (decimated for display) and two 1024×1024 crops at full processing resolution.
# Colours in the masks: blue = both methods, orange = threshold only, green = U-Net only.


# %%
def overlay(u, t):
    rgb = np.ones((*u.shape, 3), "float32")
    rgb[u & t] = (0.12, 0.35, 0.75)
    rgb[t & ~u] = (0.95, 0.55, 0.1)
    rgb[u & ~t] = (0.2, 0.7, 0.3)
    return rgb


def show_scene(name, crops, fname):
    s = scenes[name]
    d = max(1, s["db"].shape[1] // 1500)
    _, ax = plt.subplots(1 + len(crops), 2, figsize=(14, 5 + 5 * len(crops)), squeeze=False)
    ax[0, 0].imshow(s["db"][::d, ::d], cmap="gray", vmin=-25, vmax=0)
    for i, (r, c) in enumerate(crops):
        ax[0, 0].add_patch(plt.Rectangle((c / d, r / d), 1024 / d, 1024 / d, fill=False, ec="r"))
        ax[0, 0].text(c / d, r / d, str(i + 1), color="r")
    ax[0, 1].imshow(overlay(s["unet"][::d, ::d], s["thr"][::d, ::d]))
    ax[0, 0].set_title(f"{name[6:12]} σ⁰ dB (rows = range, near range at top)")
    ax[0, 1].set_title("blue both · orange threshold only · green U-Net only")
    for i, (r, c) in enumerate(crops):
        sl = (slice(r, r + 1024), slice(c, c + 1024))
        ax[i + 1, 0].imshow(s["db"][sl], cmap="gray", vmin=-25, vmax=0)
        ax[i + 1, 1].imshow(overlay(s["unet"][sl], s["thr"][sl]))
        ax[i + 1, 0].set_title(f"crop {i + 1}")
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{fname}", dpi=45)
    plt.show()


def pick_crops(name, n=2):
    """Crops with the most U-Net/threshold disagreement among tiles that contain some water."""
    s = scenes[name]
    H, W = s["db"].shape
    cand = []
    for r in range(0, H - 1024, 1024):
        for c in range(0, W - 1024, 1024):
            sl = (slice(r, r + 1024), slice(c, c + 1024))
            ok = s["ok"][sl].mean()
            wf = (s["unet"][sl] | s["thr"][sl]).mean()
            if ok > 0.95 and 0.1 < wf < 0.7:
                cand.append(((s["unet"][sl] ^ s["thr"][sl]).mean(), r, c))
    cand.sort(reverse=True)
    return [(r, c) for _, r, c in cand[:n]]


main = SCENES[0]
show_scene(main, pick_crops(main), "03_bangladesh_overview.png")

# %% [markdown]
# ## Does incidence angle matter?
#
# Smooth water reflects away from the sensor, but less so at steep incidence: at 16° some energy comes
# back. The Sentinel-1 training data never goes below 29°. If that matters, detected water should drop
# towards near range. Each point is one range bin (rows); land and water mix changes across the scene
# too, so this is suggestive rather than a controlled test.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for name, s in scenes.items():
    nb = 30
    edges = np.linspace(0, s["db"].shape[0], nb + 1).astype(int)
    inc_b, med_db, wf_u, wf_t = [], [], [], []
    for a, b in itertools.pairwise(edges):
        ok = s["ok"][a:b]
        inc_b.append(s["inc"][a:b].mean())
        med_db.append(np.nanmedian(s["db"][a:b, ::4]))
        wf_u.append(s["unet"][a:b].sum() / ok.sum())
        wf_t.append(s["thr"][a:b].sum() / ok.sum())
    tag = f"{name[6:12]} {s['meta']['sar:instrument_mode']}"
    ax[0].plot(inc_b, med_db, label=tag)
    ax[1].plot(inc_b, wf_u, label=f"{tag} U-Net")
    ax[1].plot(inc_b, wf_t, ls="--", label=f"{tag} threshold")
ax[0].set_xlabel("incidence angle (deg)")
ax[0].set_ylabel("median σ⁰ (dB)")
ax[1].set_xlabel("incidence angle (deg)")
ax[1].set_ylabel("water fraction")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_incidence.png", dpi=80)
plt.show()

# %% [markdown]
# ## How sensitive are the methods to calibration?
#
# If the absolute calibration were off by Δ dB, what would each method report? I add Δ to σ⁰ in dB on
# a 3072×3072 window of each scene and re-run both methods. A threshold moves pixels across a fixed
# line; the U-Net was trained on absolute dB too (no per-scene normalisation), so it should shift as
# well, but not necessarily the same way.

# %%
offsets = np.arange(-15, 6, 1.5)
rows = []
for name, s in scenes.items():
    H, W = s["db"].shape
    r, c = H // 2 - 1536, W // 2 - 1536
    sub = s["db"][r : r + 3072, c : c + 3072]
    ok = np.isfinite(sub)
    for o in offsets:
        rows.append(
            {
                "scene": name[6:12],
                "offset_db": o,
                "threshold": ((sub + o < T_DB) & ok).sum() / ok.sum(),
                "unet": ((unet_prob(sub + o) > CUT * 255) & ok).sum() / ok.sum(),
            }
        )
sens = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7, 3.5))
for name, g in sens.groupby("scene"):
    ax.plot(g.offset_db, g.unet, marker="o", label=f"{name} U-Net")
    ax.plot(g.offset_db, g.threshold, ls="--", label=f"{name} threshold")
ax.axvline(0, c="k", lw=0.5)
ax.set_xlabel("offset added to σ⁰ (dB)")
ax.set_ylabel("water fraction (central window)")
ax.legend(fontsize=8)
plt.savefig(f"{FIG_DIR}/03_calibration_sensitivity.png", dpi=80)
plt.show()
sens.pivot(index="offset_db", columns="scene", values=["threshold", "unet"]).round(3)

# %% [markdown]
# ## Second scene: Nepal Terai with the suspect calibration
#
# With σ⁰ as computed (median about +1 dB, ~11 dB above the Sentinel-1 training median), nothing is
# darker than the threshold, and the U-Net sees nothing it recognises as water either. Rivers are
# clearly visible in the image, so this is an input problem, not an absence of water.

# %%
show_scene(SCENES[1], pick_crops(SCENES[1]), "03_nepal_overview.png")

# %% [markdown]
# ## Save

# %%
results = {
    "framing": "open-water mapping on scenes with lots of water; no labels, no flood event association",
    "threshold_db": T_DB,
    "unet_cut_off": CUT,
    "candidates": candidates.to_dict(orient="records"),
    "scenes": {
        n: {
            **s["info"],
            "shape": list(s["db"].shape),
            "incidence_deg": [float(s["inc"][0]), float(s["inc"][-1])],
            "median_sigma0_db": float(np.nanmedian(s["db"][::7, ::7])),
            **{
                k: float(v)
                for k, v in agreement[agreement.scene == n[6:12]].iloc[0].items()
                if k != "scene"
            },
        }
        for n, s in scenes.items()
    },
    "calibration_sensitivity": sens.to_dict(orient="records"),
}
with open(f"{OUT_DIR}/03_iceye_results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)
{
    n: {
        k: v
        for k, v in r.items()
        if k in ("median_sigma0_db", "water_frac_threshold", "water_frac_unet", "agreement_iou")
    }
    for n, r in results["scenes"].items()
}

# %% [markdown]
# ## Findings (numbers from my run)
#
# | | Bangladesh coast (TGZMP3) | Nepal Terai (TUG9WS) |
# |---|---|---|
# | median σ⁰ after multilooking | -5.3 dB | +0.8 dB |
# | water fraction, threshold | 5.0% | 0.02% |
# | water fraction, U-Net | 9.4% | 0.0% |
# | agreement IoU (U-Net vs threshold) | 0.39 | n/a |
#
# - **Calibration comes first.** Two of four candidate scenes (both stripmap) could not be converted
#   to σ⁰ from the metadata at all, and one scan scene converts to values ~11 dB too bright. Both
#   methods use absolute dB, so a wrong calibration silently produces "no water".
# - **Sensitivity is large.** On the Bangladesh central window, a 3 dB error changes the water
#   fraction by a factor of about 2–3 for both methods (threshold 3.3% → 0.8% / 8.9%; U-Net 5.1% →
#   1.6% / 11.1% for +3 / -3 dB). Beyond -9 dB the U-Net switches to "almost everything is water"
#   faster than the threshold does.
# - **Incidence angle dominates the Bangladesh scene.** Median σ⁰ falls by ~13 dB from 16° to 34°
#   (land and sea mixed, so not a pure surface curve). Both methods find water almost only beyond
#   ~29°, the start of Sentinel-1's range. At steeper incidence the sea and the delta channels are
#   too bright for anything trained on Sentinel-1.
# - **The U-Net marks more of the open sea as water than the threshold does.** The sea there is
#   water by geography, so in those crops the U-Net is closer to right, but both miss most of the
#   wind-roughened sea. Without labels I can't put a number on accuracy.
# - **Probable scan-mode artefacts:** a straight brightness step across the sea (likely a sub-swath
#   boundary) and vertical stripes (likely burst seams) are visible in σ⁰ and reappear as straight
#   edges in the U-Net mask.
#
# **Next steps (phase 2 and later):** per-scene calibration checks as a pipeline gate (DN
# distribution, median σ⁰ in a plausible range), incidence-angle normalisation, and an
# independent reference (e.g. a permanent-water layer) to get any accuracy number on ICEYE.
