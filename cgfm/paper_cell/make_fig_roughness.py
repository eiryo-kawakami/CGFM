#
# Figure S4: roughness of sampled trajectories, independent vs hourly-correlated generation noise (same weights).
#   (A, B) one CGMacros next day: observed and 5 sampled trajectories, independent (A) vs hourly (B) noise
#   (C) mean absolute 15-min change      (D) SD of the 2-h moving average (meal-scale variability)
#   (E) daily SD: forecast / observed    (F) error of the next-day SD
# Metrics are computed on each sampled trajectory of the midnight forecasts and averaged; 3 seeds (points).
# Inputs: eval_v2_*/forecast_samples_midnight.npz after paper_cell/install_corrnoise.py
#         (mJEPA* = hourly noise, mJEPA*_ind = independent noise), paper_cell/tables/examples_cgmacros.csv
#
#   python paper_cell/make_fig_roughness.py
#
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import style_cell as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TESTS = {"Japan-Fukui test": "./eval_v2_PHAGEtest", "CGMacros": "./eval_v2_CGMacros"}
RUNS = ("mJEPA", "mJEPA_s2", "mJEPA_s3")
KIND = [("Observed", None, S.C["ink"]), ("Independent noise", "_ind", S.C["light"]),
        ("Hourly-correlated noise", "", S.C["phage"])]


def rough(x):
    return np.abs(np.diff(x, axis=-1)).mean(-1)


def slow_sd(x):
    k = np.ones(8) / 8
    ma = np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), -1, x)
    return ma.std(-1, ddof=1)


def stats():
    rows = []
    for ds, d in TESTS.items():
        o = pd.read_csv(os.path.join(d, "origins.csv"))
        Y = np.load(os.path.join(d, "forecasts.npz"))["y"]
        Z = np.load(os.path.join(d, "forecast_samples_midnight.npz"))
        Yd = Y[Z["origin_index"]]
        obs_sd = Yd.std(1, ddof=1)
        rows.append(dict(dataset=ds, kind="Observed", seed="", rough=rough(Yd).mean(), slow_sd=slow_sd(Yd).mean(),
                         sd_ratio=1.0, sd_mae=0.0, sd_r=1.0))
        for lab, suf, _ in KIND[1:]:
            for r in RUNS:
                Sm = Z[r + suf]                                     # [days, 16, 96]
                sd = Sm.std(2, ddof=1).mean(1)
                rows.append(dict(dataset=ds, kind=lab, seed=r, rough=rough(Sm).mean(), slow_sd=slow_sd(Sm).mean(),
                                 sd_ratio=sd.mean() / obs_sd.mean(), sd_mae=np.abs(sd - obs_sd).mean(),
                                 sd_r=np.corrcoef(sd, obs_sd)[0, 1]))
    return pd.DataFrame(rows)


def main():
    st = stats()
    st.to_csv("./paper_cell/tables/figS4_roughness.csv", index=False)
    print(st.groupby(["dataset", "kind"])[["rough", "slow_sd", "sd_ratio", "sd_mae", "sd_r"]].mean().round(3))

    fig = plt.figure(figsize=(S.W2, 92 * S.MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.55, left=0.08, right=0.99, top=0.93, bottom=0.1)
    top = gs[0].subgridspec(1, 2, wspace=0.08)
    sel = pd.read_csv("./paper_cell/tables/examples_cgmacros.csv")
    i = int(sel[sel.kind == "nextday"].i.iloc[1])               # middle-tertile next day of Figure 4A
    d = TESTS["CGMacros"]
    Z = np.load(os.path.join(d, "forecast_samples_midnight.npz"))
    p = int(np.where(Z["origin_index"] == i)[0][0])
    y = np.load(os.path.join(d, "forecasts.npz"))["y"][i]
    t = np.arange(96) / 4
    lims = []
    axs = [fig.add_subplot(top[k]) for k in range(2)]
    for a, (lab, suf) in zip(axs, (("Independent noise (as trained)", "_ind"), ("Hourly-correlated noise", ""))):
        Sm = Z["mJEPA" + suf][p]
        for j in range(5):
            a.plot(t, Sm[j], color=S.C["phage"], lw=0.5, alpha=0.7, label="Sampled next days" if j == 0 else None)
        a.plot(t, y, color=S.C["ink"], lw=0.9, label="Observed")
        a.set_title(f"{lab}\nmean |15-min change|: samples {rough(Sm).mean():.1f}, observed {rough(y):.1f} mg/dL",
                    fontsize=6)
        a.set_xlim(0, 24); a.set_xticks([0, 6, 12, 18, 24]); a.set_xlabel("Hours from midnight")
        lims.append((min(Sm.min(), y.min()), max(Sm.max(), y.max())))
    lo, hi = min(l[0] for l in lims) - 10, max(l[1] for l in lims) + 10
    for a in axs:
        a.set_ylim(lo, hi)
    axs[0].set_ylabel("Glucose (mg/dL)"); axs[1].set_yticklabels([])
    axs[0].legend(loc="upper left", fontsize=5.5)
    S.letter(axs[0], "A", x=-0.1, y=1.04); S.letter(axs[1], "B", x=-0.06, y=1.04)

    bot = gs[1].subgridspec(1, 4, wspace=0.5)
    spec = [("rough", "Mean |15-min change|\n(mg/dL)", "C"), ("slow_sd", "SD of 2-h moving average\n(mg/dL)", "D"),
            ("sd_ratio", "Daily SD,\nforecast / observed", "E"), ("sd_mae", "Error of next-day SD\n(mg/dL)", "F")]
    w = 0.26
    for k, (q, ylab, L) in enumerate(spec):
        a = fig.add_subplot(bot[k])
        kinds = KIND if q in ("rough", "slow_sd") else KIND[1:]
        for j, (lab, _, c) in enumerate(kinds):
            for x0, ds in enumerate(TESTS):
                s = st[(st.dataset == ds) & (st.kind == lab)]
                x = x0 + (j - (len(kinds) - 1) / 2) * w
                a.bar(x, s[q].mean(), w * 0.9, color=c, lw=0, label=lab if x0 == 0 else None, zorder=2)
                if len(s) > 1:
                    a.scatter(np.full(len(s), x), s[q], s=2, color="white", edgecolor=S.C["ink"], lw=0.3, zorder=3)
        if q == "sd_ratio":
            a.axhline(1, color=S.C["ink"], lw=0.5, ls=(0, (2, 1.5)))
        a.set_xticks([0, 1]); a.set_xticklabels(["Japan-Fukui\ntest", "CGMacros"])
        a.set_ylabel(ylab); a.set_xlim(-0.6, 1.6)
        S.letter(a, L, x=-0.45, y=1.02)
        if k == 0:
            a.legend(loc="upper left", fontsize=5, bbox_to_anchor=(0, 1.32), ncol=3, columnspacing=1.0,
                     handlelength=1.0)
    S.save(fig, "./paper_cell/figs/FigureS4_roughness")


if __name__ == "__main__":
    main()
