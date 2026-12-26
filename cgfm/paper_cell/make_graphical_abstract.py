#
# Graphical abstract (Cell Press: square, read top-left to bottom-right, little text). 100 x 100 mm.
#   top: CGM input -> CGFM (forecasting-only pretraining on Japan-Fukui) -> sampled next 24 h
#   bottom: four results drawn from the same source tables as Figures 2, 3, 4 and 6
# Numbers in the subtitles are read from those tables, not typed in.
#
#   python paper_cell/make_graphical_abstract.py   -> paper_cell/figs/Graphical_abstract.{pdf,png}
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

W = H = 100
TAB = "./paper_cell/tables"
EV = "./eval_v2_CGMacros"
ORG, ORG_L, BLUE, GREY, INK = S.C["phage"], "#fbe6dc", S.C["primary"], S.C["grey"], S.C["ink"]

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def rbox(x, y, w, h, fc, ec, lw=0.7, r=2.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(x0, y0, x1, y1, lw=1.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=lw, color=INK))


def txt(x, y, s, fs=7, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=fs, **kw)


def inset(x, y, w, h, frame=False):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    if frame:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.set_xticks([]); a.set_yticks([])
    else:
        a.axis("off")
    return a


# ---------------- data
o = pd.read_csv(os.path.join(EV, "origins.csv"))
F = np.load(os.path.join(EV, "forecasts.npz"))
Z = np.load(os.path.join(EV, "forecast_samples_midnight.npz"))
sel = pd.read_csv(f"{TAB}/examples_cgmacros.csv")
i = int(sel[sel.kind == "nextday"].i.iloc[2]); p = int(np.where(Z["origin_index"] == i)[0][0])
from cgm_series import load_segments  # noqa: E402
seg = {s["name"]: s for s in load_segments("../7_Dataset_Prediction_CGMacros/dataset_v2")}[o.segment[i]]
t0 = int(o.origin_index[i]); last24 = seg["g"][t0 - 96:t0]
y_next, samp = F["y"][i], Z["mJEPA"][p]
lim = (min(last24.min(), y_next.min(), samp.min()) - 8, max(last24.max(), y_next.max(), samp.max()) + 8)
t1 = pd.read_csv("./paper_ensemble/table1_mae.csv").set_index(["dataset", "method"])
cg = t1.loc[("Japan-Fukui test", "CGFM"), "mae_all_h"]; ch = t1.loc[("Japan-Fukui test", "Chronos-2"), "mae_all_h"]
nds = pd.read_csv(f"{TAB}/nd_perday_PHAGEtest.csv")
r_sd = np.corrcoef(nds.obs_sd, nds.phage_sd)[0, 1]
cl = pd.read_csv(f"{TAB}/cls_linear_probe_ci.csv").set_index(["task", "variant"]).auroc_foldmean

# ---------------- title
txt(50, 96.0, "CGFM: a compact CGM foundation model", 8.5, fontweight="bold")
txt(50, 91.6, "pretrained only to forecast the next 24 h", 7.5)

# ---------------- top row: input -> model -> samples
db_x, db_y = 9, 75
ax.add_patch(Rectangle((db_x - 6, db_y - 5), 12, 9, fc="#eaf3fb", ec=BLUE, lw=0.7))
for yy in (db_y - 5, db_y + 4):
    ax.add_patch(Ellipse((db_x, yy), 12, 3, fc="#eaf3fb", ec=BLUE, lw=0.7))
txt(db_x, 85.2, "Japan-Fukui", 6.5, fontweight="bold")
txt(db_x, 65.2, "37,177 days", 6, color=GREY)
a = inset(18, 70, 20, 10); a.plot(last24, color=INK, lw=0.9); a.set_ylim(*lim)
txt(28, 83.0, "last 24 h + 7 days", 6, color=GREY)
arrow(38.5, 75, 42.5, 75)
rbox(42.5, 67, 19, 16, ORG_L, ORG)
txt(52, 77.5, "CGFM", 9, fontweight="bold")
txt(52, 71.5, "0.73 M\nparameters", 5.8, color=GREY, linespacing=1.1)
arrow(61.5, 75, 65.5, 75)
a = inset(66, 66, 32, 18)
for j in range(6):
    a.plot(samp[j], color=ORG, lw=0.5, alpha=0.75)
a.plot(y_next, color=INK, lw=1.0); a.set_ylim(*lim)
txt(82, 85.5, "sampled next 24 h", 6.5)

# ---------------- bottom: four results
cells = [(3, 33, "Forecasts to 24 h", f"MAE {cg:.1f} vs Chronos-2 {ch:.1f} mg/dL"),
         (52, 33, "Ensemble with simple rules", "CGFM + AR(8) + 7-day profile"),
         (3, 2, "Next-day variability", f"daily SD, r = {r_sd:.2f}"),
         (52, 2, "Complication screening", "Shanghai, 112 patients")]
bw, bh = 45, 28
for x0, y0, tl, sub in cells:
    rbox(x0, y0, bw, bh, "white", S.C["light"], lw=0.6)
    txt(x0 + bw / 2, y0 + bh - 3.2, tl, 7, fontweight="bold")
    txt(x0 + bw / 2, y0 + 2.8, sub, 5.8, color=GREY)
pw, ph = 30, 15
f2 = pd.read_csv(f"{TAB}/figure2_source_data.csv")
c = f2[(f2.comparison == "mae") & (f2.dataset == "Japan-Fukui test")].sort_values("horizon_min")
a = inset(cells[0][0] + 7, cells[0][1] + 6.5, pw - 2, ph, frame=True)
for col, cc, lw in (("mae_AR(8)", S.C["ar"], 0.8), ("mae_7-day profile", S.C["profile"], 0.8),
                    ("mae_Chronos-2", S.C["chronos"], 0.8), ("mae_CGFM", ORG, 1.5)):
    a.plot(np.log(c.horizon_min), c[col], color=cc, lw=lw)
a.set_xlabel("horizon (15 min–24 h)", fontsize=5.5, labelpad=1); a.set_ylabel("error", fontsize=5.5, labelpad=1)
ends = [("mae_AR(8)", "AR", S.C["ar"]), ("mae_7-day profile", "profile", S.C["profile"]),
        ("mae_Chronos-2", "Chronos-2", S.C["chronos"]), ("mae_CGFM", "CGFM", ORG)]
ylo, yhi = a.get_ylim(); step = 0.12 * (yhi - ylo)          # labels spaced by ~1.8 mm, top-down in line order
ypos = [c[ends[0][0]].iloc[-1]]
for col, _, _ in ends[1:]:
    ypos.append(min(c[col].iloc[-1], ypos[-1] - step))
for (col, lab, cc), yv in zip(ends, ypos):
    a.text(np.log(1440) + 0.12, yv, lab, fontsize=5, color=cc, va="center", ha="left")
Wt = pd.read_csv("./paper_ensemble/table3_weights_all_h.csv")
ww = Wt[(Wt.source == "online mean, CGMacros") & (Wt.objective == "cvar")]
ys = [ww[ww.member == m].sort_values("horizon_min").weight.values for m in ("CGFM", "AR(8)", "7-day profile")]
a = inset(cells[1][0] + 9, cells[1][1] + 6.5, pw, ph, frame=True)
a.stackplot(np.log(np.arange(1, 97) * 15), ys, colors=[ORG, S.C["ar"], S.C["profile"]], lw=0)
a.set_ylim(0, 1); a.set_xlabel("horizon", fontsize=5.5, labelpad=1); a.set_ylabel("weight", fontsize=5.5, labelpad=1)
a.text(0.6, 0.35, "CGFM", transform=a.transAxes, fontsize=5.5, color="white", ha="center")
a.text(0.12, 0.8, "AR", transform=a.transAxes, fontsize=5.5, color=INK, ha="center")
a = inset(cells[2][0] + 13, cells[2][1] + 6.5, 19, ph, frame=True)
a.scatter(nds.obs_sd, nds.phage_sd, s=0.6, color=ORG, alpha=0.5, lw=0, rasterized=True)
a.plot([0, 60], [0, 60], color=INK, lw=0.5, ls=(0, (2, 1.5))); a.set_xlim(0, 60); a.set_ylim(0, 60)
a.set_xlabel("observed", fontsize=5.5, labelpad=1); a.set_ylabel("forecast", fontsize=5.5, labelpad=1)
a = inset(cells[3][0] + 7, cells[3][1] + 6.5, pw - 4, ph, frame=True)
for k, task in enumerate(("shanghai_mic", "shanghai_mac")):
    a.bar(k * 2.6, cl[(task, "fine:mean")] - 0.5, 1.0, bottom=0.5, color=ORG)
    a.bar(k * 2.6 + 1.05, cl[(task, "obs:mean")] - 0.5, 1.0, bottom=0.5, color=S.C["metrics"])
a.set_ylim(0.5, 0.9); a.set_xticks([0.5, 3.1]); a.set_xticklabels(["micro-", "macrovascular"], fontsize=5.5)
a.tick_params(axis="x", length=0, pad=1); a.set_ylabel("AUROC", fontsize=5.5, labelpad=1)
a.text(1.02, 0.85, "CGFM\nembedding", transform=a.transAxes, fontsize=5, color=ORG, va="center", linespacing=1.0)
a.text(1.02, 0.45, "CGM\nmetrics", transform=a.transAxes, fontsize=5, color=S.C["metrics"], va="center",
       linespacing=1.0)
arrow(50, 64.5, 25.5, 61.5, lw=0.6); arrow(50, 64.5, 74.5, 61.5, lw=0.6)

S.save(fig, "./paper_cell/figs/Graphical_abstract")
