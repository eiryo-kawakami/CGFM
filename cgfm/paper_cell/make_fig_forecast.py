#
# Cell-style forecasting figures.
#   Figure 2  horizon map: CGFM (3-seed mean) vs training-free baselines and zero-shot TSFMs
#   Figure 3  ensemble of CGFM with simple personal rules (CGFM + AR + profile, online weights with CVaR prior)
# Inputs: eval_v2_*/forecasts.npz, eval_v2_*/tsfm/forecasts_{tsfm,simple}.npz, ./paper_ensemble/*.csv
#   (run make_paper_ensemble.py first).
#
#   python paper_cell/make_fig_forecast.py
#
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import style_cell as S
import matplotlib.pyplot as plt
from evaluate_horizon_curve import subject_sums, boot

OUT = "./paper_cell/figs"
TAB = "./paper_cell/tables"
TESTS = {"Japan-Fukui test": "./eval_v2_PHAGEtest", "CGMacros": "./eval_v2_CGMacros"}
NSUB = {"Japan-Fukui test": "315 persons", "CGMacros": "45 participants"}
HM = np.arange(1, 97) * 15
FREE = {"locf": "Last value", "linear": "Linear extrapolation", "seasonal": "Previous day",
        "profile": "7-day profile", "ar": "AR(8)"}
STYLE = {  # label: (colour, linestyle, linewidth)
    "Last value": (S.C["grey"], (0, (1, 1)), 0.8), "Previous day": (S.C["light"], "-", 0.8),
    "Ridge (Japan-Fukui-trained)": (S.C["grey"], (0, (4, 1.5)), 0.8),
    "AR(8)": (S.C["ar"], "-", 0.9), "7-day profile": (S.C["profile"], "-", 0.9),
    "Chronos-2": (S.C["chronos"], (0, (3, 1.2)), 1.0), "TimesFM-2.5": (S.C["ref"], (0, (3, 1.2)), 1.0),
    "CGFM": (S.C["phage"], "-", 1.4),
}


def load(d):
    Z = dict(np.load(os.path.join(d, "forecasts.npz")))
    T = dict(np.load(os.path.join(d, "tsfm", "forecasts_tsfm.npz")))
    R = dict(np.load(os.path.join(d, "tsfm", "forecasts_simple.npz")))
    subj = pd.read_csv(os.path.join(d, "origins.csv")).subject.values
    F = {lab: Z[k] for k, lab in FREE.items()}
    F["Ridge (Japan-Fukui-trained)"] = R["ridgeP"]
    F["Chronos-2"], F["TimesFM-2.5"] = T["chronos2_672"], T["timesfm25_672"]
    F["CGFM"] = np.mean([Z[k] for k in ("mJEPA", "mJEPA_s2", "mJEPA_s3")], 0)
    return Z["y"], subj, F


def paired(A, B, Y, subj, rng):
    D = np.abs(A - Y) - np.abs(B - Y)
    Sd, n = subject_sums(D, subj)
    lo, hi, _ = boot(Sd, n, rng, 2000)
    S1, _ = subject_sums(np.abs(A - Y), subj); S2, _ = subject_sums(np.abs(B - Y), subj)
    return D.mean(0), lo, hi, (S1 < S2).mean(0)


def examples(axs):
    """Example forecasts in CGMacros (cases chosen by make_examples.py with a fixed rule)."""
    Z = np.load("./paper_cell/tables/examples_cgmacros.npz")
    sel = pd.read_csv("./paper_cell/tables/examples_cgmacros.csv")
    th = np.arange(1, 97) / 4
    hh = np.arange(-47, 1) / 4
    title = {"lower tertile": "Lower glucose tertile", "middle tertile": "Middle glucose tertile",
             "upper tertile": "Upper glucose tertile", "failure: overprediction": "Lower tertile, failure case"}
    rows = np.where(sel.kind == "rolling")[0]
    lo_y = min(Z["y"][rows].min(), Z["hist"][rows, -48:].min()) - 10
    hi_y = max(Z["y"][rows].max(), Z["hist"][rows, -48:].max(), np.quantile(Z["samples"][rows], 0.9, 1).max()) + 45
    for a, r in zip(axs, rows):
        q10, q90 = np.quantile(Z["samples"][r], [0.1, 0.9], 0)
        a.fill_between(th, q10, q90, color=S.C["phage"], alpha=0.22, lw=0, label="CGFM 10–90% of samples")
        a.plot(np.r_[hh, th], np.r_[Z["hist"][r, -48:], Z["y"][r]], color=S.C["ink"], lw=0.8, label="Observed")
        a.plot(th, Z["ar"][r], color=S.C["ar"], lw=0.7, label="AR(8)")
        a.plot(th, Z["chronos"][r], color=S.C["chronos"], lw=0.7, ls=(0, (3, 1.2)), label="Chronos-2")
        a.plot(th, Z["cgfm"][r], color=S.C["phage"], lw=1.1, label="CGFM")
        a.axvline(0, color=S.C["grey"], lw=0.5, ls=(0, (2, 1.5)))
        t0 = str(sel.origin_time[r])[-5:]
        a.set_title(f"{title[sel.case[r]]} (origin {t0})", fontsize=6)
        a.set_xlim(-12, 24); a.set_xticks([-12, 0, 6, 12, 18, 24]); a.set_ylim(lo_y, hi_y)
        a.set_xlabel("Hours from forecast origin")
        if a is not axs[0]:
            a.set_yticklabels([])
    axs[0].set_ylabel("Glucose (mg/dL)")
    axs[-1].legend(loc="upper right", fontsize=5, ncol=1, handlelength=1.4, borderaxespad=0.2)


def fig_horizon(rng):
    fig = plt.figure(figsize=(S.W2, 150 * S.MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 2.25], hspace=0.22, left=0.075, right=0.99, top=0.965,
                          bottom=0.055)
    ex = [fig.add_subplot(c) for c in gs[0].subgridspec(1, 4, wspace=0.12)]
    g2 = gs[1].subgridspec(2, 2, height_ratios=[1.25, 1], hspace=0.32, wspace=0.22)
    ax = np.array([[fig.add_subplot(g2[i, j]) for j in range(2)] for i in range(2)])
    examples(ex)
    rows = []
    for j, (ds, d) in enumerate(TESTS.items()):
        Y, subj, F = load(d)
        mae = {k: np.abs(P - Y).mean(0) for k, P in F.items()}
        for k in STYLE:
            if k == "Last value":       # leaves the axis after 1 h; kept in the source data
                continue
            c, ls, lw = STYLE[k]
            ax[0, j].plot(HM, mae[k], color=c, ls=ls, lw=lw, label=k, zorder=3 if k == "CGFM" else 2)
        ax[0, j].set_title(f"{ds} ({NSUB[ds]})")
        ax[0, j].set_ylabel("MAE (mg/dL)")
        top = max(mae[k][-1] for k in ("CGFM", "7-day profile", "AR(8)", "Chronos-2"))
        ax[0, j].set_ylim(0, top * 1.22)
        # best training-free baseline at each horizon (per-horizon minimum)
        free = np.stack([mae[FREE[k]] for k in FREE])
        bi = free.argmin(0)
        best = np.stack([F[FREE[list(FREE)[b]]][:, h] for h, b in enumerate(bi)], 1)
        for ref, Bm, col, lab in ((best, "best", S.C["grey"], "CGFM − best training-free baseline"),
                                  (F["Chronos-2"], "chronos", S.C["chronos"], "CGFM − Chronos-2")):
            m, lo, hi, win = paired(F["CGFM"], ref, Y, subj, rng)
            ax[1, j].plot(HM, m, color=col, lw=1.1, label=lab)
            ax[1, j].fill_between(HM, lo, hi, color=col, alpha=0.2, lw=0)
            for h in range(96):
                rows.append(dict(dataset=ds, comparison=Bm, horizon_min=HM[h], delta=m[h], ci_lo=lo[h], ci_hi=hi[h],
                                 subject_win_rate=win[h], best_baseline=FREE[list(FREE)[bi[h]]] if Bm == "best" else ""))
        ax[1, j].axhline(0, color=S.C["ink"], lw=0.5)
        ax[1, j].set_ylabel("Difference in MAE (mg/dL)")
        ax[1, j].set_xlabel("Forecast horizon")
        for h in range(96):
            rows.append(dict(dataset=ds, comparison="mae", horizon_min=HM[h],
                             **{f"mae_{k}": mae[k][h] for k in STYLE}))
    for a in ax.ravel():
        S.htick(a)
    ax[0, 0].legend(loc="lower right", ncol=2, fontsize=5.5, columnspacing=1.0)
    ax[1, 0].legend(loc="upper right", fontsize=5.5)
    for a, l in zip(ax.ravel(), "BCDE"):
        S.letter(a, l, x=-0.12)
    S.letter(ex[0], "A", x=-0.3, y=1.04)
    S.save(fig, os.path.join(OUT, "Figure2_horizon_map"))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "figure2_source_data.csv"), index=False)


def fig_ensemble():
    E = "./paper_ensemble"
    cur = pd.read_csv(os.path.join(E, "curve_mae.csv"))
    pc = pd.read_csv(os.path.join(E, "curve_pairwise.csv"))
    W = pd.read_csv(os.path.join(E, "table3_weights_all_h.csv"))
    P = "CGFM + AR + profile (online, CVaR prior)"
    R = "CGFM + Chronos-2 (online, CVaR prior)"
    show = [("AR(8)", S.C["ar"], "-", 0.8), ("7-day profile", S.C["profile"], "-", 0.8),
            ("Chronos-2", S.C["chronos"], (0, (3, 1.2)), 1.0), ("CGFM", S.C["phage"], "-", 1.0),
            (R, S.C["ref"], (0, (3, 1.2)), 1.0), (P, S.C["primary"], "-", 1.5)]
    lab = {P: "Ensemble: CGFM + AR + profile", R: "Reference: CGFM + Chronos-2"}
    fig = plt.figure(figsize=(S.W2, 150 * S.MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1, 0.8], hspace=0.45, wspace=0.22, left=0.075, right=0.99, top=0.96, bottom=0.06)
    for j, ds in enumerate(("Japan-Fukui test", "CGMacros")):
        a = fig.add_subplot(gs[0, j]); b = fig.add_subplot(gs[1, j]); w = fig.add_subplot(gs[2, j])
        c = cur[cur.dataset == ds]
        for m, col, ls, lw in show:
            cm = c[c.method == m]
            a.plot(cm.horizon_min, cm.mae, color=col, ls=ls, lw=lw, label=lab.get(m, m), zorder=3 if m == P else 2)
        top = c[c.method.isin([m for m, *_ in show])].mae.max()
        a.set_ylim(0, top * 1.08); a.set_ylabel("MAE (mg/dL)"); a.set_title(f"{ds} ({NSUB[ds]})")
        p = pc[pc.dataset == ds]
        for ref, col in (("CGFM", S.C["phage"]), ("Chronos-2", S.C["chronos"])):
            pr = p[p.vs == ref]
            b.plot(pr.horizon_min, pr.delta, color=col, lw=1.1, label=f"Ensemble − {ref}")
            b.fill_between(pr.horizon_min, pr.lo, pr.hi, color=col, alpha=0.2, lw=0)
        b.axhline(0, color=S.C["ink"], lw=0.5); b.set_ylabel("Difference in MAE (mg/dL)")
        ww = W[(W.source == f"online mean, {ds}") & (W.objective == "cvar")]
        mem = [("CGFM", S.C["phage"]), ("AR(8)", S.C["ar"]), ("7-day profile", S.C["profile"])]
        ys = [ww[ww.member == m].sort_values("horizon_min").weight.values for m, _ in mem]
        w.stackplot(HM, ys, colors=[c_ for _, c_ in mem], labels=[m for m, _ in mem], edgecolor="white", lw=0.4)
        vp = W[(W.source == "validation prior") & (W.objective == "cvar") & (W.member == "CGFM")].sort_values("horizon_min")
        w.plot(vp.horizon_min, vp.weight, color=S.C["ink"], lw=0.8, ls=(0, (2, 1)), label="CGFM, validation prior")
        txt = dict(fontsize=6, ha="center", va="center")
        w.text(240, 0.3, "CGFM", color="white", **txt); w.text(24, 0.72, "AR(8)", color=S.C["ink"], **txt)
        if j == 1:
            w.text(500, 0.95, "7-day profile", color=S.C["ink"], **txt)
        w.set_ylim(0, 1); w.set_ylabel("Mean weight"); w.set_xlabel("Forecast horizon")
        for x_ in (a, b, w):
            S.htick(x_)
        if j == 0:
            a.legend(loc="lower right", fontsize=5.5)
            b.legend(loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=5.5)
        S.letter(a, "ABCDEF"[j]); S.letter(b, "ABCDEF"[2 + j]); S.letter(w, "ABCDEF"[4 + j])
    S.save(fig, os.path.join(OUT, "Figure3_ensemble"))


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    rng = np.random.default_rng(0)
    fig_horizon(rng)
    fig_ensemble()
    print("font:", S.FONT, "->", OUT)


if __name__ == "__main__":
    main()
