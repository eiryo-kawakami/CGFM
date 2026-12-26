#
# Learning curves from train_rolling.py history.csv
#
#   python plot_learning_curve.py ./exp/roll_A1_main_cpu                 # one run
#   python plot_learning_curve.py ./exp/roll_A1_main ./exp/roll_A4_scratch --labels "from exp11" "scratch"
#
# Panels: (a) training and validation loss, (b) validation MAE at 15 min / 1 h / 4 h / 24 h-mean.
# The selected checkpoint (lowest validation loss) is marked; the end of training by early
# stopping is noted. Saves learning_curve.pdf / .png in the first run directory (or --out).
#

import os
import json
import argparse

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HORIZONS = [("val_mae_15min", "15 min"), ("val_mae_60min", "1 h"), ("val_mae_240min", "4 h"),
            ("val_mae_mean", "mean over 24 h")]


def load(run):
    h = pd.read_csv(os.path.join(run, "history.csv"))
    h = h[pd.to_numeric(h["epoch"], errors="coerce").notna()].copy()
    h["epoch"] = h["epoch"].astype(int)
    cfg = {}
    p = os.path.join(run, "config.json")
    if os.path.exists(p):
        cfg = json.load(open(p))
    return h, cfg


def plot(runs, labels, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (run, lab) in enumerate(zip(runs, labels)):
        h, cfg = load(run)
        c = colors[i % len(colors)]
        best = h.loc[h["val_loss"].idxmin()]
        tr = h[h["epoch"] > 0]
        ax[0].plot(tr["epoch"], tr["train_loss"], "--", color=c, lw=1.2, label=f"{lab} train")
        ax[0].plot(h["epoch"], h["val_loss"], "-o", color=c, ms=3, lw=1.6, label=f"{lab} validation")
        ax[0].axvline(best["epoch"], color=c, ls=":", lw=1)
        ax[0].annotate(f"selected: epoch {int(best['epoch'])}", (best["epoch"], best["val_loss"]),
                       textcoords="offset points", xytext=(5, 8), fontsize=8, color=c)
        stopped = cfg.get("epochs") and h["epoch"].max() < cfg["epochs"]
        if stopped:
            ax[0].annotate("early stop", (h["epoch"].max(), h["val_loss"].iloc[-1]),
                           textcoords="offset points", xytext=(-10, -14), fontsize=8, color=c)
        for j, (col, name) in enumerate(HORIZONS):
            if col in h:
                ax[1].plot(h["epoch"], h[col], ["-", "--", "-.", ":"][j], color=c, lw=1.4,
                           label=f"{lab}: {name}" if len(runs) > 1 else name)
        ax[1].axvline(best["epoch"], color=c, ls=":", lw=1)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss (normalised units)")
    ax[0].set_title("a  Training and validation loss", loc="left")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation MAE (mg/dL)")
    ax[1].set_title("b  Validation MAE by forecast horizon", loc="left")
    for a in ax:
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        a.legend(fontsize=8, frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, "Epoch 0 = initial model before training. Dotted line: checkpoint with the lowest "
             "validation loss (used for evaluation).", fontsize=7, color="0.4")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("pdf", "png"):
        plt.savefig(f"{out}.{ext}", dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories containing history.csv")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="output path without extension")
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    out = a.out or os.path.join(a.runs[0], "learning_curve")
    plot(a.runs, labels, out)
    print("saved", out + ".pdf / .png")


if __name__ == "__main__":
    main()
