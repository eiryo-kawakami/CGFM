#
# Figure: next-day glycaemic metrics from forecasts issued at 00:00 (Cell style, full width).
#   (A) between-person r and (B) within-person r of daily mean, SD, CV, TIR: previous day, profile,
#       Base (point forecast), CGFM (metrics of sampled trajectories), for Japan-Fukui test and CGMacros
#   (D) error of each next-day metric (mean, GMI, SD, CV, TIR, TAR, TBR) relative to repeating the previous day;
#       filled circle = CGFM error differs from the previous day (95% subject-bootstrap CI excludes 0)
#   (E) observed vs forecast daily SD (Japan-Fukui test), CGFM sampled trajectories
# Inputs: eval_v2_*/nextday_metrics/nextday_metrics_summary.csv (+ _paired.csv),
#         paper_cell/tables/nd_perday_<test>.csv (compute_nextday.py)
#
#   python paper_cell/make_fig_nextday.py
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
from matplotlib.patches import Patch  # noqa: E402

TAB = "./paper_cell/tables"
TESTS = {"PHAGEtest": ("./eval_v2_PHAGEtest", "Japan-Fukui test (186 people, 865 days)"),
         "CGMacros": ("./eval_v2_CGMacros", "CGMacros (45 people, 343 days)")}
METRICS = [("Mean glucose", "Mean"), ("SD", "SD"), ("CV", "CV"), ("TIR 70-180", "TIR"), ("TAR >180", "TAR"),
           ("TBR <70", "TBR")]
ALL = [("Mean glucose", "Mean"), ("GMI", "GMI")] + METRICS[1:]        # GMI is linear in mean (same r)
METH = [  # label, runs, colour
    ("Previous day", ["seasonal"], S.C["light"]),
    ("Profile of earlier days", ["profile"], S.C["profile"]),
    ("Base", ["Base", "Base_s2", "Base_s3"], S.C["grey"]),
    ("CGFM", ["mJEPA_gen", "mJEPA_s2_gen", "mJEPA_s3_gen"], S.C["phage"]),
]


def summarise():
    rows = []
    for test, (d, _) in TESTS.items():
        t = pd.read_csv(f"{d}/nextday_metrics/nextday_metrics_summary.csv")
        for met, short in ALL:
            for lab, runs, _ in METH:
                s = t[(t.metric == met) & t.method.isin(runs)]
                r = dict(test=test, metric=short, method=lab, n_seeds=len(s))
                for q in ("r_between", "r_within", "direction_acc", "mae"):
                    r[q] = s[q].mean()
                    r[q + "_sd"] = s[q].std(ddof=1) if len(s) > 1 else np.nan
                    r[q + "_lo"] = s[q + "_lo"].mean(); r[q + "_hi"] = s[q + "_hi"].mean()
                    r[q + "_seeds"] = list(s[q].values)
                rows.append(r)
    return pd.DataFrame(rows)


def paired():
    """CGFM (each seed) minus previous day / profile / Base: subject-bootstrap p from the eval files."""
    rows = []
    for test, (d, _) in TESTS.items():
        p = pd.read_csv(f"{d}/nextday_metrics/nextday_metrics_paired.csv")
        for met, short in ALL:
            for ref in ("seasonal", "profile"):
                for q in ("r_within", "mae"):
                    s = p[(p.metric == met) & (p.reference == ref) & (p.quantity == q) &
                          p.model.isin(["mJEPA_gen", "mJEPA_s2_gen", "mJEPA_s3_gen"])]
                    rows.append(dict(test=test, metric=short, reference=ref, quantity=q, diff=s["diff"].mean(),
                                     ci_lo=s.ci_lo.mean(), ci_hi=s.ci_hi.mean(), p_max_over_seeds=s.p_boot.max()))
    return pd.DataFrame(rows)


def bars(ax, sm, test, q, ylim, ylabel=None, show_x=True):
    w = 0.2
    for i, (met, short) in enumerate(METRICS):
        for j, (lab, runs, c) in enumerate(METH):
            r = sm[(sm.test == test) & (sm.metric == short) & (sm.method == lab)].iloc[0]
            x = i + (j - 1.5) * w
            v = r[q]
            ax.bar(x, v, w * 0.88, color=c, lw=0, zorder=2)
            ax.errorbar(x, v, yerr=[[max(v - r[q + "_lo"], 0)], [max(r[q + "_hi"] - v, 0)]], fmt="none",
                        ecolor=S.C["ink"], elinewidth=0.45, capsize=0, zorder=3)
            if len(runs) > 1:
                ax.scatter(np.full(3, x), r[q + "_seeds"], s=1.6, color="white", edgecolor=S.C["ink"],
                           linewidth=0.25, zorder=4)
    ax.axhline(0, color=S.C["ink"], lw=0.5)
    ax.set_xticks(range(len(METRICS))); ax.set_xticklabels([m[1] for m in METRICS] if show_x else [])
    ax.set_ylim(*ylim); ax.set_xlim(-0.5, len(METRICS) - 0.5)
    if ylabel:
        ax.set_ylabel(ylabel)


def scatter(ax, pdd, col, colour, label):
    x, y = pdd["obs_sd"], pdd[col]
    ax.scatter(x, y, s=1.2, color=colour, alpha=0.5, lw=0, rasterized=True)
    lim = (0, 70)
    ax.plot(lim, lim, color=S.C["ink"], lw=0.5, ls=(0, (2, 2)))
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
    ax.set_xticks([0, 20, 40, 60]); ax.set_yticks([0, 20, 40, 60])
    rb = np.corrcoef(x, y)[0, 1]
    dx = x - pdd.groupby("subject")["obs_sd"].transform("mean")
    dy = y - pdd.groupby("subject")[col].transform("mean")
    rw = np.corrcoef(dx, dy)[0, 1]
    mae = np.mean(np.abs(x - y))
    ax.text(0.04, 0.97, f"{label}\nbetween r = {rb:.2f}\nwithin r = {rw:.2f}\nMAE = {mae:.1f}",
            transform=ax.transAxes, va="top", fontsize=5.5)
    ax.set_xlabel("Observed daily SD (mg/dL)")
    return dict(label=label, r_between=rb, r_within=rw, mae=mae)


def _stats(x, y, subj):
    x, y = np.asarray(x), np.asarray(y)
    dx = x - pd.Series(x).groupby(np.asarray(subj)).transform("mean").values
    dy = y - pd.Series(y).groupby(np.asarray(subj)).transform("mean").values
    return np.corrcoef(x, y)[0, 1], np.corrcoef(dx, dy)[0, 1], np.mean(np.abs(x - y))


def ratio(ax, sm, pr, test, ylabel=True):
    """error of each next-day metric relative to repeating the previous day (1 = same error)."""
    ref = sm[(sm.test == test) & (sm.method == "Previous day")].set_index("metric").mae
    off = {"Profile of earlier days": -0.22, "Base": 0.0, "CGFM": 0.22}
    for lab, runs, c in METH[1:]:
        for i, (_, short) in enumerate(ALL):
            r = sm[(sm.test == test) & (sm.metric == short) & (sm.method == lab)].iloc[0]
            x = i + off[lab]
            if lab == "CGFM":
                q = pr[(pr.test == test) & (pr.metric == short) & (pr.reference == "seasonal") & (pr.quantity == "mae")]
                sig = len(q) and (q.ci_hi.iloc[0] < 0 or q.ci_lo.iloc[0] > 0)
                ax.scatter(np.full(len(r.mae_seeds), x), np.array(r.mae_seeds) / ref[short], s=2, color=c,
                           alpha=0.5, lw=0, zorder=3)
                ax.scatter([x], [r.mae / ref[short]], s=16, marker="o", zorder=4,
                           facecolor=c if sig else "white", edgecolor=c, linewidth=0.8)
            else:
                ax.scatter([x], [r.mae / ref[short]], s=10, marker="D" if lab == "Base" else "s", color=c, zorder=3,
                           lw=0)
    ax.axhline(1, color=S.C["ink"], lw=0.5, ls=(0, (2, 1.5)))
    ax.set_xticks(range(len(ALL))); ax.set_xticklabels([m[1] for m in ALL])
    ax.set_xlim(-0.6, len(ALL) - 0.4); ax.set_ylim(0.4, 2.2)
    if ylabel:
        ax.set_ylabel("Error of next-day metric\nrelative to previous day")


def examples(axs):
    """Next-day examples in CGMacros (one day per glucose tertile, chosen by make_examples.py)."""
    Z = np.load("./paper_cell/tables/examples_cgmacros.npz")
    sel = pd.read_csv("./paper_cell/tables/examples_cgmacros.csv")
    rows = np.where(sel.kind == "nextday")[0]
    t = np.arange(96) / 4
    lo = min(Z["y"][rows].min(), Z["hist"][rows].min()) - 10
    hi = max(Z["y"][rows].max(), Z["hist"][rows].max(), np.nanmax(Z["nd_samples"][rows])) + 35
    for k, (a, r) in enumerate(zip(axs, rows)):
        a.plot(t - 24, Z["hist"][r], color=S.C["grey"], lw=0.7, label="Previous day (observed)")
        for j in range(5):
            a.plot(t, Z["nd_samples"][r, j], color=S.C["phage"], lw=0.45, alpha=0.65,
                   label="CGFM sampled next days" if j == 0 else None)
        a.plot(t, Z["y"][r], color=S.C["ink"], lw=0.9, label="Observed next day")
        a.axvline(0, color=S.C["grey"], lw=0.5, ls=(0, (2, 1.5)))
        obs_sd = Z["y"][r].std(ddof=1); fc_sd = np.nanmean(Z["nd_samples"][r].std(1, ddof=1))
        a.set_title(["Lower", "Middle", "Upper"][k] + f" glucose tertile\ndaily SD: observed {obs_sd:.0f}, forecast "
                    f"{fc_sd:.0f} mg/dL", fontsize=5.6)
        a.set_xlim(-24, 24); a.set_xticks([-24, -12, 0, 6, 12, 18, 24])
        a.set_xticklabels(["−24", "−12", "0:00", "6", "12", "18", "24"])
        a.set_ylim(lo, hi); a.set_xlabel("Hours from midnight")
        if k:
            a.set_yticklabels([])
    axs[0].set_ylabel("Glucose (mg/dL)")
    axs[0].legend(loc="upper left", fontsize=5, handlelength=1.4, borderaxespad=0.2, bbox_to_anchor=(0, 1.0))
    S.letter(axs[0], "A", x=-0.2, y=1.04)


def main():
    sm = summarise()
    pr = paired()
    pr.to_csv(f"{TAB}/nd_paired_vs_baselines.csv", index=False)

    fig = plt.figure(figsize=(S.W2, 5.5))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[0.62, 2.05], hspace=0.40, left=0.075, right=0.975, top=0.955,
                           bottom=0.04)
    examples([fig.add_subplot(c) for c in gs0[0].subgridspec(1, 3, wspace=0.12)])
    gs = gs0[1].subgridspec(2, 1, height_ratios=[1, 1.05], hspace=0.42)
    top = gs[0].subgridspec(1, 4, wspace=0.28)
    aA = [fig.add_subplot(top[0]), fig.add_subplot(top[1])]
    aB = [fig.add_subplot(top[2]), fig.add_subplot(top[3])]
    for k, test in enumerate(TESTS):
        bars(aA[k], sm, test, "r_between", (0, 1.0), "Between-person r" if k == 0 else None)
        bars(aB[k], sm, test, "r_within", (-0.2, 1.0), "Within-person r" if k == 0 else None)
        for ax in (aA[k], aB[k]):
            ax.set_title(["Japan-Fukui test", "CGMacros"][k], fontsize=6.5, loc="center")
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.45, 1.45, 0.8], wspace=0.32)
    aC = [fig.add_subplot(bot[0]), fig.add_subplot(bot[1])]
    for k, test in enumerate(TESTS):
        ratio(aC[k], sm, pr, test, ylabel=(k == 0))
        aC[k].set_title(["Japan-Fukui test", "CGMacros"][k], fontsize=6.5, loc="center")
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="", color=S.C["phage"], markersize=4, label="CGFM, CI excludes 1"),
          Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=S.C["phage"], markersize=4,
                 label="CGFM, n.s."),
          Line2D([], [], marker="s", ls="", color=S.C["profile"], markersize=3.5, label="Profile of earlier days"),
          Line2D([], [], marker="D", ls="", color=S.C["grey"], markersize=3.5, label="Base")]
    aC[1].legend(handles=hd, loc="upper right", fontsize=5.3, handletextpad=0.3, borderaxespad=0.2)
    pd_ = pd.read_csv(f"{TAB}/nd_perday_PHAGEtest.csv")
    aD = fig.add_subplot(bot[2])
    sc = [scatter(aD, pd_, "phage_sd", S.C["phage"], "CGFM, Japan-Fukui"),
          dict(label="Previous day", **{k_: v_ for k_, v_ in zip(("r_between", "r_within", "mae"),
               _stats(pd_.obs_sd, pd_.prevday_sd, pd_.subject))})]
    aD.set_ylabel("Forecast daily SD (mg/dL)")
    aA[0].legend(handles=[Patch(color=c, label=l) for l, _, c in METH], loc="upper left",
                 bbox_to_anchor=(0.0, 1.32), ncol=4, columnspacing=1.0, handlelength=1.0, handletextpad=0.4)
    S.letter(aA[0], "B", x=-0.3, y=1.08); S.letter(aB[0], "C", x=-0.3, y=1.08)
    S.letter(aC[0], "D", x=-0.17, y=1.04); S.letter(aD, "E", x=-0.42, y=1.04)
    S.save(fig, "./paper_cell/figs/fig_nextday")

    # table
    t = sm.copy()

    def f(r, q, nd=2):
        s = f"{r[q]:.{nd}f} ({r[q + '_lo']:.{nd}f}, {r[q + '_hi']:.{nd}f})"
        return s + (f" ± {r[q + '_sd']:.{nd}f}" if np.isfinite(r[q + "_sd"]) else "")
    t["Between-person r"] = t.apply(lambda r: f(r, "r_between"), axis=1)
    t["Within-person r"] = t.apply(lambda r: f(r, "r_within"), axis=1)
    t["MAE"] = t.apply(lambda r: f(r, "mae", 1), axis=1)
    t["Direction acc."] = t.apply(lambda r: f"{r.direction_acc:.2f}", axis=1)
    t = t.rename(columns={"test": "Test set", "metric": "Metric", "method": "Method"})
    tabutil.write(t[["Test set", "Metric", "Method", "Between-person r", "Within-person r", "MAE", "Direction acc."]],
                  f"{TAB}/tab_nextday",
                  "Next-day metrics from forecasts issued at 00:00. Value (95% subject-bootstrap CI, mean of the "
                  "seeds' CIs) ± SD over 3 seeds for Base and CGFM. CGFM metrics are computed on each of "
                  "16 sampled trajectories and averaged; Base uses its point forecast.", "tab:nextday")
    pd.DataFrame(sc).to_csv(f"{TAB}/nd_scatter_stats_PHAGEtest.csv", index=False)
    print(t[["Test set", "Metric", "Method", "Between-person r", "Within-person r", "MAE"]].to_string())
    print(pr.round(3).to_string())


if __name__ == "__main__":
    main()
