#
# Figure: what each design choice contributes (Cell style, full width).
#   (A, B) leave-one-out: MAE change when a component is removed from Full (3 seeds), by horizon window,
#          Japan-Fukui test (A) and CGMacros (B); grey band = +/- 1 SD of Full over 3 seeds
#   (C) data size: 24-h mean MAE vs fraction of Japan-Fukui training sessions
#   (D) rolling origins vs midnight-only training origins: MAE vs horizon
#   (E) CGMacros: zero-shot CGFM / Full vs fine-tuned Full vs trained from scratch (5-fold CV)
#   (F) per-person level normalisation: MAE(mLN) - MAE(CGFM) vs horizon, 3 seeds each
#   (G) accuracy vs realism: 24-h mean trajectory MAE vs error of next-day SD
# Inputs: paper_cell/tables/abl_*.csv (compute_ablation.py), eval_v2_*/nextday_metrics/*.csv
#
#   python paper_cell/make_fig_ablation.py
#
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import style_cell as S  # noqa: E402
import tabutil  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TAB = "./paper_cell/tables"
TESTS = ["PHAGEtest", "CGMacros"]
TNAME = {"PHAGEtest": "Japan-Fukui test", "CGMacros": "CGMacros"}
COMP = [("mAmp", "Amplitude loss"), ("mProf", "7-day profile"), ("mGen", "Generative decoder"),
        ("mAug", "Augmentation + mask"), ("mLong", "7-day context"), ("mSE", "State/event stream"),
        ("mJEPA", "JEPA loss (= CGFM)"), ("Base", "All of the above (Base)")]
WIN = [("0-1 h", "0–1 h", "#222222", "o"), ("1-4 h", "1–4 h", "#8a8a85", "s"), ("4-24 h", "4–24 h", "#c4c4bf", "D")]


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def forest(ax, test, show_labels):
    d = pd.read_csv(f"{TAB}/abl_forecast_vs_Full_{test}.csv")
    yy = np.arange(len(COMP))[::-1]
    sd = d[(d.group == "Full")].set_index("window").ref_seed_sd
    band = sd[["0-1 h", "1-4 h", "4-24 h"]].max()
    ax.axvspan(-band, band, color=S.C["light"], alpha=0.6, lw=0, zorder=0)
    ax.axvline(0, color=S.C["ink"], lw=0.5, zorder=1)
    off = {"0-1 h": 0.22, "1-4 h": 0.0, "4-24 h": -0.22}
    for y, (g, lab) in zip(yy, COMP):
        for wn, wl, c, mk in WIN:
            r = d[(d.group == g) & (d.window == wn)].iloc[0]
            col = S.C["phage"] if g == "mJEPA" else c
            ax.errorbar(r["diff"], y + off[wn], xerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt=mk,
                        ms=2.4, color=col, mec=col, mfc=col if wn != "4-24 h" else "white", mew=0.5,
                        elinewidth=0.5, capsize=0, zorder=3)
            if np.isfinite(r.seed_sd):
                ax.plot([r["diff"] - r.seed_sd, r["diff"] + r.seed_sd], [y + off[wn] - 0.09] * 2, color=col, lw=1.4,
                        alpha=0.35, solid_capstyle="butt", zorder=2)
    ax.set_yticks(yy); ax.set_yticklabels([c[1] for c in COMP] if show_labels else [])
    if show_labels:
        ax.get_yticklabels()[6].set_color(S.C["phage"])
    ax.set_ylim(-0.6, len(COMP) - 0.4)
    ax.set_xlabel("ΔMAE when removed (mg/dL)")
    ax.set_title(TNAME[test], fontsize=6.5, loc="center")
    ax.text(0.99, 0.02, "worse →", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color=S.C["grey"])
    ax.text(0.01, 0.02, "← better", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5, color=S.C["grey"])
    return d


def curves(test):
    return pd.read_csv(f"{TAB}/abl_horizon_curves_{test}.csv")


def main():
    fig = plt.figure(figsize=(S.W2, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.48, left=0.155, right=0.985, top=0.95, bottom=0.08)
    top = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 0.75], wspace=0.12)
    aA = fig.add_subplot(top[0]); aB = fig.add_subplot(top[1])
    dA = forest(aA, "PHAGEtest", True); dB = forest(aB, "CGMacros", False)
    for ax in (aA, aB):
        ax.set_xlim(-0.9, 3.4)
    aA.legend(handles=[Line2D([], [], marker=mk, ls="none", color=c, mfc=c if wn != "4-24 h" else "white", ms=3, label=wl)
                       for wn, wl, c, mk in WIN] +
              [plt.Rectangle((0, 0), 1, 1, color=S.C["light"], alpha=0.6, label="±1 SD of Full (3 seeds)")],
              loc="lower right", bbox_to_anchor=(1.0, 0.08), fontsize=5.5, handlelength=1.0, borderaxespad=0.2)

    # (C) data size
    aC = fig.add_subplot(top[2])
    frac = [10, 30, 100]
    for test, mk, ls in (("PHAGEtest", "o", "-"), ("CGMacros", "s", (0, (3, 1.5)))):
        t = curves(test)
        m = [t[t.group == g].mae.mean() for g in ("Full10", "Full30", "Full")]
        sd = t[t.group == "Full"].groupby("horizon_min").seed_sd.first()
        # seed SD of the 24-h mean from the comparison table
        d = pd.read_csv(f"{TAB}/abl_forecast_vs_Full_{test}.csv")
        s24 = d[(d.group == "Full") & (d.window == "24-h mean")].ref_seed_sd.iloc[0]
        aC.plot(frac, m, marker=mk, ls=ls, color=S.C["ink"], ms=3, lw=0.8, mfc="white" if test == "CGMacros" else S.C["ink"],
                label=TNAME[test])
        aC.errorbar([100], [m[-1]], yerr=[s24], fmt="none", ecolor=S.C["ink"], elinewidth=0.6, capsize=1.5)
        mj = t[t.group == "mJEPA"].mae.mean()
        aC.plot([100], [mj], marker="*", color=S.C["phage"], ms=5, ls="none", zorder=4)
    aC.plot([], [], marker="*", color=S.C["phage"], ms=5, ls="none", label="CGFM (100%)")
    aC.set_xscale("log"); aC.set_xticks(frac); aC.set_xticklabels(["10%", "30%", "100%"])
    aC.minorticks_off()
    aC.set_xlabel("Japan-Fukui training persons"); aC.set_ylabel("MAE, 24-h mean (mg/dL)")
    aC.legend(loc="upper right", fontsize=5.5, handlelength=1.6)
    lo_, hi_ = aC.get_ylim(); aC.set_ylim(np.floor(lo_ - 0.3), np.ceil(hi_ + 1.5))   # v3: data-driven

    bot = gs[1].subgridspec(1, 4, wspace=0.42)
    # (D) midnight-only
    aD = fig.add_subplot(bot[0])
    for test, ls in (("PHAGEtest", "-"), ("CGMacros", (0, (3, 1.5)))):
        t = curves(test)
        for g, c in (("Full", S.C["ink"]), ("FullMid", S.C["grey"])):
            u = t[t.group == g]
            aD.plot(u.horizon_min, u.mae, color=c, ls=ls, lw=0.9)
    S.htick(aD, ticks=(15, 60, 240, 1440))
    aD.set_xlabel("Forecast horizon"); aD.set_ylabel("MAE (mg/dL)")
    aD.legend(handles=[Line2D([], [], color=S.C["ink"], lw=0.9, label="Rolling origins"),
                       Line2D([], [], color=S.C["grey"], lw=0.9, label="Midnight only"),
                       Line2D([], [], color=S.C["ink"], lw=0.7, ls="-", label="Japan-Fukui test"),
                       Line2D([], [], color=S.C["ink"], lw=0.7, ls=(0, (3, 1.5)), label="CGMacros")],
              loc="lower right", fontsize=5.2, handlelength=1.6, borderaxespad=0.1)
    aD.set_ylim(0, 25)

    # (E) CGMacros fine-tune / scratch
    aE = fig.add_subplot(bot[1])
    t = curves("CGMacros")
    for g, c, lab, lw in (("CGMscratch", S.C["grey"], "Scratch on CGMacros", 0.9),
                          ("CGMft", S.C["ink"], "Full, fine-tuned", 0.9),
                          ("Full", S.C["ink"], "Full, zero-shot", 0.9),
                          ("mJEPA", S.C["phage"], "CGFM, zero-shot", 1.2)):
        u = t[t.group == g]
        aE.plot(u.horizon_min, u.mae, color=c, lw=lw, ls=(0, (3, 1.5)) if g == "Full" else "-", label=lab)
        if g == "mJEPA":
            aE.fill_between(u.horizon_min, u.mae - u.seed_sd, u.mae + u.seed_sd, color=c, alpha=0.25, lw=0)
    S.htick(aE, ticks=(15, 60, 240, 1440))
    aE.set_xlabel("Forecast horizon"); aE.set_ylabel("MAE, CGMacros (mg/dL)")
    aE.legend(loc="lower right", fontsize=5.2, handlelength=1.6, borderaxespad=0.1)
    aE.set_ylim(0, 25)

    # (F) level normalisation: windows, both tests, paired bootstrap CI (3 seeds each)
    aF = fig.add_subplot(bot[2])
    wins = ["0-1 h", "1-4 h", "4-24 h", "24-h mean"]
    for k, (test, c) in enumerate((("PHAGEtest", S.C["ink"]), ("CGMacros", S.C["grey"]))):
        d = pd.read_csv(f"{TAB}/abl_forecast_vs_mJEPA_{test}.csv")
        for i, wn in enumerate(wins):
            r = d[(d.group == "mLN") & (d.window == wn)].iloc[0]
            x = i + (k - 0.5) * 0.3
            aF.errorbar(x, r["diff"], yerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt="o", ms=2.6,
                        color=c, mfc=c if k == 0 else "white", mew=0.6, elinewidth=0.6, capsize=0, zorder=3)
            sdr = r.ref_seed_sd
            if i == 0 and k == 0:
                pass
        # CGFM seed SD band per window (same for both markers of a window)
    for i, wn in enumerate(wins):
        sds = [pd.read_csv(f"{TAB}/abl_forecast_vs_mJEPA_{t}.csv").query("group == 'mJEPA' and window == @wn").ref_seed_sd.iloc[0]
               for t in ("PHAGEtest", "CGMacros")]
        for k, sd_ in enumerate(sds):
            x = i + (k - 0.5) * 0.3
            aF.add_patch(plt.Rectangle((x - 0.12, -sd_), 0.24, 2 * sd_, color=S.C["phage"], alpha=0.18, lw=0, zorder=1))
    aF.axhline(0, color=S.C["phage"], lw=0.7, zorder=2)
    aF.set_xticks(range(4)); aF.set_xticklabels(["0–1 h", "1–4 h", "4–24 h", "24 h\nmean"])
    aF.set_xlim(-0.5, 3.5); aF.set_ylim(-0.65, 0.32)
    aF.set_xlabel("Forecast horizon window")
    aF.set_ylabel("ΔMAE, + level norm. − CGFM\n(mg/dL)")
    aF.legend(handles=[Line2D([], [], marker="o", ls="none", color=S.C["ink"], ms=2.6, label="Japan-Fukui test"),
                       Line2D([], [], marker="o", ls="none", color=S.C["grey"], mfc="white", ms=2.6, label="CGMacros"),
                       plt.Rectangle((0, 0), 1, 1, color=S.C["phage"], alpha=0.18, label="±1 SD CGFM seeds")],
              loc="lower left", fontsize=5.2, handlelength=1.0, borderaxespad=0.1)

    # (G) accuracy vs realism (Japan-Fukui test)
    aG = fig.add_subplot(bot[3])
    nd = pd.read_csv("./eval_v2_PHAGEtest/nextday_metrics/nextday_metrics_summary.csv")
    nd = nd[nd.metric == "SD"].set_index("method")
    hc = curves("PHAGEtest")
    pts = [("Full", ["Full_gen", "Full_s2_gen", "Full_s3_gen"], "Full"), ("mAmp", ["mAmp_gen"], "−amplitude"),
           ("mProf", ["mProf_gen"], "−profile"), ("mGen", ["mGen"], "−generative"), ("mAug", ["mAug_gen"], "−augment."),
           ("mLong", ["mLong_gen"], "−context"), ("mSE", ["mSE_gen"], "−state/event"),
           ("Base", ["Base", "Base_s2", "Base_s3"], "Base"), ("Full10", ["Full10_gen"], "10% data"),
           ("Full30", ["Full30_gen"], "30% data"),
           ("mJEPA", ["mJEPA_gen", "mJEPA_s2_gen", "mJEPA_s3_gen"], "CGFM")]
    rows = []
    pos = {g: None for g in ("Full", "mAug", "mJEPA", "mSE", "mProf", "mLong", "mAmp", "Base")}   # v3: placed below
    for g, runs, lab in pts:
        x = hc[hc.group == g].mae.mean(); y = nd.loc[runs, "mae"].mean()
        rows.append(dict(model=g, label=lab, mae_24h_mean=x, nextday_SD_mae=y))
        c = S.C["phage"] if g == "mJEPA" else S.C["ink"] if g in ("Full", "Base") else S.C["grey"]
        if g not in pos:
            continue
        aG.plot(x, y, "o", ms=3 if g == "mJEPA" else 2.4, color=c, zorder=3)
        off = {"Full": (8, -8, "left"), "mAug": (10, 10, "left"), "mJEPA": (12, 1, "left"), "mSE": (14, -5, "left"),
               "mProf": (0, -12, "center"), "mLong": (-4, 10, "right"), "mAmp": (4, 0, "left"), "Base": (4, 0, "left")}[g]
        aG.annotate(lab, (x, y), (off[0], off[1]), textcoords="offset points", fontsize=5, color=c, ha=off[2],
                    va="center", arrowprops=dict(arrowstyle="-", color=c, lw=0.3, shrinkA=0, shrinkB=1.5)
                    if abs(off[0]) + abs(off[1]) > 6 else None)
    r = [q for q in rows if q["model"] == "mGen"][0]
    aG.annotate(f"−generative\n({r['mae_24h_mean']:.1f}, {r['nextday_SD_mae']:.1f}) →", (0.99, 0.45),
                xycoords="axes fraction", ha="right", va="bottom", fontsize=5, color=S.C["grey"])
    aG.set_xlabel("MAE, 24-h mean (mg/dL)"); aG.set_ylabel("Error of next-day SD (mg/dL)")
    xs = [q["mae_24h_mean"] for q in rows if q["model"] in pos]; ys = [q["nextday_SD_mae"] for q in rows if q["model"] in pos]
    aG.set_xlim(min(xs) - 0.05, max(xs) + 0.25); aG.set_ylim(min(ys) - 0.8, max(ys) + 0.8)   # v3: data-driven
    pd.DataFrame(rows).to_csv(f"{TAB}/abl_tradeoff_PHAGEtest.csv", index=False)

    for ax, l, x in ((aA, "A", -0.52), (aB, "B", -0.06), (aC, "C", -0.3), (aD, "D", -0.3), (aE, "E", -0.3),
                     (aF, "F", -0.36), (aG, "G", -0.3)):
        S.letter(ax, l, x=x, y=1.03)
    S.save(fig, "./paper_cell/figs/fig_ablation")

    # ------------------------------------------------------------------ tables
    lab = dict(COMP) | {"FullMid": "Midnight origins only", "Full10": "10% of data", "Full30": "30% of data",
                        "CGMft": "Fine-tuned on CGMacros", "CGMscratch": "CGMacros only (scratch)",
                        "mLN": "CGFM + level normalisation", "Full": "Full (reference)",
                        "Final": "CGFM + hourly-noise fine-tune (Final)"}
    out = []
    for test in TESTS:
        for ref, groups in (("Full", ["Base", "mAmp", "mProf", "mGen", "mAug", "mLong", "mSE", "mJEPA",
                                       "FullMid", "Full30", "Full10"] + (["CGMft", "CGMscratch"] if test == "CGMacros" else [])),
                            ("mJEPA", ["Full", "Base", "mLN", "Final"] + (["CGMft", "CGMscratch"] if test == "CGMacros" else []))):
            d = pd.read_csv(f"{TAB}/abl_forecast_vs_{ref}_{test}.csv")
            for g in [g for g in groups if g in set(d.group)]:   # v3: no Final model
                r = {"Test set": TNAME[test], "Reference": "Full" if ref == "Full" else "CGFM",
                     "Variant": ("Full − " + lab[g]) if (ref == "Full" and g in dict(COMP) and g != "Base") else lab.get(g, g),
                     "seeds": int(d[d.group == g].n_seeds.iloc[0])}
                for wn in ("0-1 h", "1-4 h", "4-24 h", "24-h mean"):
                    x = d[(d.group == g) & (d.window == wn)].iloc[0]
                    r[wn.replace("-", "–")] = f"{x['diff']:+.2f} [{x.ci_lo:+.2f}, {x.ci_hi:+.2f}]{stars(x.p_boot)}"
                r["MAE 24-h mean"] = f"{d[(d.group == g) & (d.window == '24-h mean')].mae.iloc[0]:.2f}"
                out.append(r)
        d = pd.read_csv(f"{TAB}/abl_forecast_vs_Full_{test}.csv")
        for ref in ("Full", "mJEPA"):
            x = d[(d.group == ref) & (d.window == "24-h mean")].iloc[0]
            out.append({"Test set": TNAME[test], "Reference": "seed SD", "Variant": f"{lab.get(ref, 'CGFM')} seed SD",
                        "seeds": 3, "24–h mean": f"{x.seed_sd:.2f}", "MAE 24-h mean": f"{x.mae:.2f}"})
    tabutil.write(pd.DataFrame(out).fillna(""), f"{TAB}/tab_ablation_forecast",
                  "MAE difference (mg/dL; variant − reference) by horizon window, 95% CI from 2,000 subject "
                  "bootstrap resamples (paired); * p<0.05, ** p<0.01, *** p<0.001. Groups with 3 seeds are "
                  "averaged over seeds.", "tab:ablation")
    print(pd.DataFrame(out).to_string())


if __name__ == "__main__":
    main()
