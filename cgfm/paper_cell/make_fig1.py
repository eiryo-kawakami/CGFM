#
# Figure 1 (overview), schematic version with little text. Canvas 174 x 118 mm in mm coordinates.
#   A  Data: cohort icon, split bar (train / validation / test), external cohorts as icons
#   B  CGFM: the three inputs drawn from real data (CGMacros example: last 24 h, the 7 previous days at the same
#      clock time, 7 x 24 hourly patches) -> encoder (4 layers) -> generative decoder (+ noise z, AR shortcut)
#      -> sampled next-day trajectories (hourly-correlated noise)
#   C  Forecasts from every 15-min origin (vs midnight only), full width
#   (the results thumbnails moved to the graphical abstract: make_graphical_abstract.py)
#
#   python paper_cell/make_fig1.py   -> paper_cell/figs/Figure1_overview.{pdf,png}
#
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
os.chdir(os.path.dirname(HERE))
import style_cell as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle  # noqa: E402

W, H, Y0 = 174, 94, 25
TAB = "./paper_cell/tables"
EV = "./eval_v2_CGMacros"
BLUE, BLUE_L, GREY = S.C["primary"], "#9ec5f4", S.C["grey"]
ORG, ORG_L = S.C["phage"], "#fbe6dc"

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(Y0, Y0 + H); ax.axis("off")


def rbox(x, y, w, h, fc, ec, lw=0.6, r=1.4, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def arrow(x0, y0, x1, y1, c=S.C["ink"], lw=0.7, ms=6, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=5))


def txt(x, y, s, fs=6, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=fs, **kw)


def inset(x, y, w, h, frame=False):
    a = fig.add_axes([x / W, (y - Y0) / H, w / W, h / H])
    if not frame:
        a.axis("off")
    else:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.set_xticks([]); a.set_yticks([])
    return a


def letter(x, y, s):
    ax.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")


# ------------------------------------------------------------------ example data (CGMacros, public)
o = pd.read_csv(os.path.join(EV, "origins.csv"))
F = np.load(os.path.join(EV, "forecasts.npz"))
Z = np.load(os.path.join(EV, "forecast_samples_midnight.npz"))        # mJEPA = hourly-correlated noise
sel = pd.read_csv(f"{TAB}/examples_cgmacros.csv")
i = int(sel[sel.kind == "nextday"].i.iloc[2])                           # upper-tertile day of Figure 4A
p = int(np.where(Z["origin_index"] == i)[0][0])
from cgm_series import load_segments  # noqa: E402
seg = {s["name"]: s for s in load_segments("../7_Dataset_Prediction_CGMacros/dataset_v2")}[o.segment[i]]
t0 = int(o.origin_index[i]); g = seg["g"]
last24 = g[t0 - 96:t0]
days7 = np.stack([g[t0 - 96 * k:t0 - 96 * (k - 1)] if t0 - 96 * k >= 0 else np.full(96, np.nan) for k in range(1, 8)])
hourly = np.nanmean(days7.reshape(7, 24, 4), 2)
y_next = F["y"][i]; samp = Z["mJEPA"][p]
lim = (np.nanmin([last24.min(), y_next.min(), samp.min()]) - 8, np.nanmax([last24.max(), y_next.max(), samp.max()]) + 8)

# ====================================================================== A: data
letter(0, 117.8, "A")
txt(6, 115.6, "Data", 7, ha="left", fontweight="bold")
# pretraining cohort: database icon -> three sets
cx, cy = 9, 101.5
ax.add_patch(Rectangle((cx - 6.5, cy - 5), 13, 9, fc="#eaf3fb", ec=BLUE, lw=0.6, zorder=1))
for yy in (cy - 5, cy + 4):
    ax.add_patch(Ellipse((cx, yy), 13, 3.2, fc="#eaf3fb", ec=BLUE, lw=0.6, zorder=2))
txt(cx, 110.0, "Japan-Fukui", 6.6, fontweight="bold")
txt(29, 91.0, "3,389 persons · 37,177 days", 5.6, color=GREY)
for k, (lab, nn, c) in enumerate([("Pretraining", "2,745", BLUE), ("Validation", "305", BLUE_L),
                                  ("Internal test", "339", GREY)]):
    yb = 106.0 - k * 6.4
    rbox(22, yb, 35, 5.2, "white", c, lw=0.6, r=1.0)
    ax.add_patch(Rectangle((22.8, yb + 1.15), 2.9, 2.9, fc=c, ec="none"))
    txt(27.5, yb + 2.6, lab, 6.0, ha="left")
    txt(56, yb + 2.6, nn, 6.0, ha="right", fontweight="bold")
    arrow(cx + 6.8, cy, 22, yb + 2.6, lw=0.5, ms=4)
# external cohorts: what they are and what they were used for
txt(1, 87.2, "External cohorts (no retraining)", 6.0, ha="left", fontweight="bold")
ext = [("CGMacros", "USA · 45 adults", "healthy, prediabetes, T2D", "Forecasting", "curve"),
       ("Shanghai T1DM/T2DM", "China · 112 patients", "T1D vs T2D, complications", "Screening", "roc"),
       ("Colás", "Spain · 208 at risk", "incident T2D", "Screening", "roc")]
for k, (name, where, what, use, icon) in enumerate(ext):
    yb = 77.4 - k * 8.4
    rbox(1, yb, 56, 7.6, "#fdf0e6", ORG, lw=0.6, r=1.0)
    a = inset(2.0, yb + 1.0, 6.0, 5.6)
    if icon == "curve":
        tt = np.linspace(0, 1, 60); yy_ = np.sin(tt * 9) * np.exp(-tt) + tt * 0.3
        a.plot(tt, yy_, color=S.C["ink"], lw=0.6); a.plot(tt[35:], yy_[35:] + 0.1, color=ORG, lw=0.8)
    else:
        f = np.linspace(0, 1, 50); a.plot(f, f ** 0.35, color=ORG, lw=0.8)
        a.plot([0, 1], [0, 1], color=GREY, lw=0.4, ls=(0, (2, 1))); a.set_xlim(0, 1); a.set_ylim(0, 1)
    txt(9.5, yb + 5.2, name, 6.0, ha="left", fontweight="bold")
    txt(9.5, yb + 2.0, f"{where} · {what}", 5.6, ha="left", color=S.C["ink"])
    txt(56, yb + 5.2, use, 5.6, ha="right", color=ORG)

# ====================================================================== B: CGFM
letter(60, 117.8, "B")
txt(66, 115.6, "CGFM: pretrained only to forecast · 0.73 M parameters", 7, ha="left", fontweight="bold")
ix, iw, ih = 61.5, 26, 10.5
a = inset(ix, 98.5, iw, ih); a.plot(last24, color=S.C["ink"], lw=0.7); a.set_ylim(*lim)
txt(ix + iw / 2, 110.6, "Last 24 h", 6.0)
a = inset(ix, 81.5, iw, ih)
for d_ in days7:
    a.plot(d_, color=GREY, lw=0.35, alpha=0.6)
a.plot(np.nanmean(days7, 0), color=BLUE, lw=0.9); a.set_ylim(*lim)
txt(ix + iw / 2, 93.8, "Same clock time, previous 7 days", 6.0)
a = inset(ix + 1, 64, iw - 2, 10)
a.imshow(hourly, aspect="auto", cmap="Blues", interpolation="nearest")
txt(ix + iw / 2, 76.6, "7 days × 24 hourly patches", 6.0)
ex, ey = 92, 70
for k in range(4):
    rbox(ex + k * 1.3, ey + k * 1.3, 16, 30, ORG_L, ORG, lw=0.5)
txt(ex + 12, ey + 19, "Encoder", 7, fontweight="bold")
txt(ex + 12, ey + 14.2, "4 layers", 6.0, color=GREY)
for yy in (103.5, 86.5, 69):
    arrow(ix + iw + 0.4, yy, ex - 0.3, min(max(yy, ey + 4), ey + 27))
dx = 117
rbox(dx, 70, 19, 32, ORG_L, ORG)
txt(dx + 9.5, 96.0, "Generative", 7, fontweight="bold"); txt(dx + 9.5, 92.0, "decoder", 7, fontweight="bold")
for k in range(13):
    ax.plot([dx + 2.5 + k * 1.1] * 2, [74, 77.5], color=ORG, lw=0.5)
txt(dx + 9.5, 80.8, "96 time queries", 5.8, color=GREY)
arrow(ex + 20, 86, dx, 86)
a = inset(dx + 4, 104.5, 11, 6)
xx = np.linspace(-3, 3, 60); a.fill_between(xx, np.exp(-xx ** 2 / 2), color=GREY, alpha=0.5, lw=0)
txt(dx + 17.5, 108, "noise z", 6.0, ha="left")
arrow(dx + 9.5, 104.5, dx + 9.5, 102.2)
rbox(dx, 61.5, 19, 6, "white", GREY, lw=0.5)
txt(dx + 9.5, 64.5, "AR shortcut", 6.0)
arrow(dx + 9.5, 67.5, dx + 9.5, 70)
a = inset(140, 73, 33.5, 30)
for j in range(6):
    a.plot(samp[j], color=ORG, lw=0.45, alpha=0.75)
a.plot(y_next, color=S.C["ink"], lw=0.9); a.set_ylim(*lim)
txt(156.5, 106.5, "Next 24 h", 6.4, fontweight="bold")
txt(156.5, 70.0, "black: observed\norange: sampled", 5.6, color=GREY, linespacing=1.1)
arrow(dx + 19, 86, 140, 86)

# ====================================================================== C: every origin (full width)
letter(0, 59.0, "C")
txt(6, 56.8, "Training and evaluation forecasts from every 15-min origin", 7, ha="left", fontweight="bold")
a = inset(2, 27, 110, 25)
seq = np.r_[last24, y_next]
a.plot(seq, color=S.C["ink"], lw=0.8)
top = np.nanmax(seq)
for t_ in range(2, 192, 6):
    a.plot([t_, t_], [top + 4, top + 9], color=BLUE, lw=0.5)
a.axvspan(40, 136, color=BLUE, alpha=0.10, lw=0)
a.annotate("", xy=(136, top + 14), xytext=(40, top + 14),
           arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.6, mutation_scale=5))
a.text(64, top + 16, "24-h target of one origin", color=BLUE, fontsize=5.8, ha="center", va="bottom")
a.axvline(96, color=S.C["metrics"], lw=0.7, ls=(0, (2, 1.5)))
a.set_ylim(lim[0], top + 26); a.set_xlim(0, 192)
tx0, tx1 = 118, 173
for k, (lab, step, c, yv) in enumerate([("CGFM: origins every 15 min", 1, BLUE, 46),
                                        ("Day-by-day generation: midnight only", 96, S.C["metrics"], 35)]):
    ax.plot([tx0, tx1], [yv, yv], color=S.C["ink"], lw=0.5)
    for t_ in range(0, 288, step if step > 1 else 3):
        xx_ = tx0 + (tx1 - tx0) * t_ / 288
        ax.plot([xx_, xx_], [yv, yv + (2.6 if step > 1 else 1.6)], color=c, lw=0.6 if step > 1 else 0.35)
    txt(tx0, yv + 4.4, lab, 6.0, ha="left", color=c)
for dd, lab in enumerate(["day 1", "day 2", "day 3"]):
    txt(tx0 + (tx1 - tx0) * (dd + 0.5) / 3, 32.0, lab, 5.6, color=GREY)
txt(tx0, 27.0, "Midnight-only training: +1.7 mg/dL (Figure 5)", 5.8, ha="left", color=GREY)

S.save(fig, "./paper_cell/figs/Figure1_overview")
