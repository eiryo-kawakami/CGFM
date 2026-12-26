#
# Figure: patient-level classification from CGFM (Cell style, full width).
#   (A) linear probe: embedding vs standard CGM metrics vs sampled-next-day summaries vs embedding+metrics
#   (B) MLP protocol of CGMformer (same 5-fold split): CGFM vs CGMformer vs Base
#   (C) linear-probe AUROC of the ablation runs (dot plot; band = CGFM mean +/- seed SD)
# Inputs: paper_cell/tables/cls_linear_probe_ci.csv, cls_mlp_protocol.csv (compute_classification.py),
#         ablation_summary_per_run.csv, readout_v3_ln_per_run.csv
#
#   python paper_cell/make_fig_classification.py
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
from matplotlib.lines import Line2D  # noqa: E402

TAB = "./paper_cell/tables"
TASKS = ["shanghai_1vs2", "shanghai_mic", "shanghai_mac", "colas_t2d"]
TLAB = {"shanghai_1vs2": "T1D vs T2D\n(n = 112)", "shanghai_mic": "Microvascular\ncomplications (n = 112)",
        "shanghai_mac": "Macrovascular\ncomplications (n = 112)", "colas_t2d": "Incident T2D\n(n = 208)"}
TSHORT = {"shanghai_1vs2": "T1D vs T2D", "shanghai_mic": "Microvascular", "shanghai_mac": "Macrovascular",
          "colas_t2d": "Incident T2D"}
PH = S.C["phage"]
VAR = [  # variant, label, face, edge, hatch
    ("fine:mean", "Embedding", PH, PH, None),
    ("fine+obs:mean", "Embedding + CGM metrics", "white", PH, "//////"),
    ("gen:mean", "Metrics of sampled next days", "#f6c3ad", "#f6c3ad", None),
    ("obs:mean", "Standard CGM metrics", S.C["metrics"], S.C["metrics"], None),
]


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def bracket(ax, x0, x1, y, txt, h=0.012):
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=S.C["ink"], lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y + h + 0.004, txt, ha="center", va="bottom", fontsize=5.5)


def panel_a(ax, lp):
    w = 0.19
    for i, t in enumerate(TASKS):
        for j, (v, lab, fc, ec, ht) in enumerate(VAR):
            r = lp[(lp.task == t) & (lp.variant == v)].iloc[0]
            x = i + (j - 1.5) * w
            ax.bar(x, r.auroc_foldmean, w * 0.9, color=fc, edgecolor=ec, hatch=ht, lw=0.6, zorder=2)
            ax.errorbar(x, r.auroc_foldmean, yerr=[[r.auroc_foldmean - r.ci_lo], [r.ci_hi - r.auroc_foldmean]],
                        fmt="none", ecolor=S.C["ink"], elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3)
            if v != "obs:mean":
                ax.scatter(np.full(3, x) + np.array([-0.035, 0, 0.035]), [r.seed1, r.seed2, r.seed3], s=2.5,
                           color="white", edgecolor=S.C["ink"], linewidth=0.3, zorder=4)
        # embedding vs metrics bracket
        r = lp[(lp.task == t) & (lp.variant == "fine:mean")].iloc[0]
        top = lp[lp.task == t].ci_hi.max()
        bracket(ax, i - 1.5 * w, i + 1.5 * w, min(top + 0.015, 1.0), stars(r.p_vs_obs))
    ax.axhline(0.5, color=S.C["grey"], lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([TLAB[t] for t in TASKS])
    ax.set_ylim(0.4, 1.06); ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.set_ylabel("AUROC (linear probe)")
    ax.set_xlim(-0.55, 3.55)
    h = [Patch(facecolor=fc, edgecolor=ec, hatch=ht, lw=0.6, label=lab) for v, lab, fc, ec, ht in VAR]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.16), ncol=4, columnspacing=0.9,
              handlelength=1.2, handletextpad=0.4)


def panel_b(ax, mlp):
    order = [("CGFM", PH), ("CGMformer", S.C["other"]), ("Base", S.C["grey"])]
    w = 0.26
    for i, t in enumerate(TASKS):
        for j, (m, c) in enumerate(order):
            r = mlp[(mlp.task == t) & (mlp.model == m)].iloc[0]
            x = i + (j - 1) * w
            ax.bar(x, r.auroc_pooled, w * 0.88, color=c, lw=0, zorder=2)
            ax.errorbar(x, r.auroc_pooled, yerr=[[r.auroc_pooled - r.pooled_ci_lo], [r.pooled_ci_hi - r.auroc_pooled]],
                        fmt="none", ecolor=S.C["ink"], elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3)
        rc = mlp[(mlp.task == t) & (mlp.model == "CGMformer")].iloc[0]
        top = mlp[mlp.task == t][["pooled_ci_hi"]].values[:2].max()
        bracket(ax, i - w, i, min(top + 0.015, 1.0), stars(rc.p_phage_vs_model))
    ax.axhline(0.5, color=S.C["grey"], lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([TSHORT[t] for t in TASKS], rotation=25, ha="right",
                                                rotation_mode="anchor")
    ax.set_ylim(0.4, 1.06); ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.set_ylabel("AUROC (MLP head, pooled out-of-fold)")
    ax.set_xlim(-0.5, 3.5)
    ax.legend(handles=[Patch(color=c, label=m) for m, c in order], loc="upper left",
              bbox_to_anchor=(0.0, 1.16), ncol=3, columnspacing=0.8, handlelength=1.0, handletextpad=0.4)


ABL = [  # label, runs, kind
    ("CGFM", ["mJEPA", "mJEPA_s2", "mJEPA_s3"], "phage"),
    ("+ JEPA loss (Full)", ["Full", "Full_s2", "Full_s3"], "full"),
    ("+ level normalisation", ["mLN", "mLN_s2", "mLN_s3"], "abl"),
    ("Full, no history input", ["Full_nohist"], "abl"),
    ("Full − amplitude loss", ["mAmp"], "abl"),
    ("Full − 7-day profile", ["mProf"], "abl"),
    ("Full − generative decoder", ["mGen"], "abl"),
    ("Full − augmentation", ["mAug"], "abl"),
    ("Full − 7-day context", ["mLong"], "abl"),
    ("Full − state/event stream", ["mSE"], "abl"),
    ("Full, midnight origins only", ["FullMid"], "abl"),
    ("Full, 30% of data", ["Full30"], "abl"),
    ("Full, 10% of data", ["Full10"], "abl"),
    ("Base (no components)", ["Base", "Base_s2", "Base_s3"], "base"),
]


def ablation_table():
    pr = pd.read_csv("./ablation_summary_per_run.csv").set_index("run")
    ln = pd.read_csv("./readout_v3_ln_per_run.csv")
    ln = ln[ln.variant == "fine:mean"].pivot(index="run", columns="task", values="AUROC")
    rows = []
    for lab, runs, kind in ABL:
        for t in TASKS:
            vals = [ln.loc[r, t] if r.startswith("mLN") else pr.loc[r, f"AUROC_lin_{t}"] for r in runs]
            rows.append(dict(model=lab, kind=kind, task=t, n_seeds=len(vals), mean=np.mean(vals),
                             sd=np.std(vals, ddof=1) if len(vals) > 1 else np.nan, values=vals))
    return pd.DataFrame(rows)


def panel_c(axs, ab):
    labs = [a[0] for a in ABL]
    yy = np.arange(len(labs))[::-1]
    for k, (ax, t) in enumerate(zip(axs, TASKS)):
        d = ab[ab.task == t].set_index("model")
        ph, fu = d.loc["CGFM"], d.loc["+ JEPA loss (Full)"]
        ax.axvspan(ph["mean"] - ph["sd"], ph["mean"] + ph["sd"], color=PH, alpha=0.18, lw=0, zorder=0)
        ax.axvline(ph["mean"], color=PH, lw=0.6, zorder=1)
        ax.axvspan(fu["mean"] - fu["sd"], fu["mean"] + fu["sd"], color=S.C["grey"], alpha=0.15, lw=0, zorder=0)
        for y, lab in zip(yy, labs):
            r = d.loc[lab]
            c = PH if r.kind == "phage" else S.C["ink"] if r.kind in ("full", "base") else S.C["grey"]
            if np.isfinite(r["sd"]):
                ax.errorbar(r["mean"], y, xerr=r["sd"], fmt="o", ms=2.6, color=c, mec=c, elinewidth=0.6,
                            capsize=0, zorder=3)
            else:
                ax.plot(r["mean"], y, "o", ms=2.6, mfc="white", mec=c, mew=0.6, zorder=3)
        ax.set_yticks(yy)
        ax.set_yticklabels(labs if k == 0 else [])
        ax.set_ylim(-0.7, len(labs) - 0.3)
        lo = d["mean"].min() - 0.03; hi = d["mean"].max() + 0.03
        ax.set_xlim(np.floor(lo * 20) / 20, np.ceil(hi * 20) / 20)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.1)); ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.set_xlabel("AUROC")
        ax.set_title(TSHORT[t], fontsize=6.5, loc="center")
        for lbl in ax.get_xticklabels():
            lbl.set_fontsize(5.5)
    if True:
        axs[0].get_yticklabels()[0].set_color(PH)


def tables(lp, mlp, ab):
    vl = {v: lab for v, lab, *_ in VAR}
    t = lp.copy()
    t["Readout"] = t.variant.map(vl)
    t["AUROC (95% CI)"] = t.apply(lambda r: f"{r.auroc_foldmean:.3f} ({r.ci_lo:.3f}–{r.ci_hi:.3f})", axis=1)
    t["seed SD"] = t.seed_sd.map(lambda v: f"{v:.3f}" if v > 0 else "–")
    t["Δ vs metrics (95% CI)"] = t.apply(lambda r: "–" if r.variant == "obs:mean" else
                                         f"{r.diff_vs_obs_pooled:+.3f} ({r.diff_ci_lo:+.3f}, {r.diff_ci_hi:+.3f})", axis=1)
    t["p"] = t.apply(lambda r: "–" if r.variant == "obs:mean" else f"{r.p_vs_obs:.3f}", axis=1)
    t["Task"] = t.task.map(TSHORT)
    tabutil.write(t[["Task", "Readout", "AUROC (95% CI)", "seed SD", "Δ vs metrics (95% CI)", "p"]],
                  f"{TAB}/tab_classification_linear",
                  "Linear-probe AUROC (fold mean over 5-fold x 10 CV, mean of 3 CGFM seeds); 95% CI and "
                  "paired difference vs standard CGM metrics from 2,000 patient bootstrap resamples of pooled "
                  "out-of-fold scores.", "tab:cls_linear")
    m = mlp.copy()
    m["Task"] = m.task.map(TSHORT)
    m["AUROC pooled (95% CI)"] = m.apply(lambda r: f"{r.auroc_pooled:.3f} ({r.pooled_ci_lo:.3f}–{r.pooled_ci_hi:.3f})", axis=1)
    m["AUROC fold mean ± fold SD"] = m.apply(lambda r: f"{r.auroc_foldmean:.3f} ± {r.fold_sd:.3f}", axis=1)
    m["seeds"] = m.n_seeds
    m["p (CGFM vs model)"] = m.p_phage_vs_model.map(lambda v: "–" if not np.isfinite(v) else f"{v:.3f}")
    tabutil.write(m[["Task", "model", "seeds", "AUROC pooled (95% CI)", "AUROC fold mean ± fold SD", "p (CGFM vs model)"]],
                  f"{TAB}/tab_classification_mlp",
                  "MLP-head protocol of CGMformer (one 5-fold split, seed 3333, identical for all models).",
                  "tab:cls_mlp")
    a = ab.copy()
    a["AUROC"] = a.apply(lambda r: f"{r['mean']:.3f}" + (f" ± {r['sd']:.3f}" if np.isfinite(r["sd"]) else ""), axis=1)
    w = a.pivot(index="model", columns="task", values="AUROC").loc[[x[0] for x in ABL], TASKS]
    w.columns = [TSHORT[c] for c in w.columns]
    w.insert(0, "seeds", [len(x[1]) for x in ABL])
    w = w.reset_index().rename(columns={"model": "Model"})
    tabutil.write(w, f"{TAB}/tab_classification_ablation",
                  "Linear-probe AUROC (embedding, patient mean) of all training variants; mean ± SD over seeds "
                  "where 3 seeds exist.", "tab:cls_ablation")


def main():
    lp = pd.read_csv(f"{TAB}/cls_linear_probe_ci.csv")
    mlp = pd.read_csv(f"{TAB}/cls_mlp_protocol.csv")
    ab = ablation_table()
    tables(lp, mlp, ab)

    fig = plt.figure(figsize=(S.W2, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.5, left=0.06, right=0.99, top=0.93, bottom=0.07)
    top = gs[0].subgridspec(1, 2, width_ratios=[2.1, 1], wspace=0.32)
    axA = fig.add_subplot(top[0]); axB = fig.add_subplot(top[1])
    bot = gs[1].subgridspec(1, 5, width_ratios=[0.62, 1, 1, 1, 1], wspace=0.13)
    axC = [fig.add_subplot(bot[k + 1]) for k in range(4)]
    panel_a(axA, lp); panel_b(axB, mlp); panel_c(axC, ab)
    S.letter(axA, "A", x=-0.085, y=1.1); S.letter(axB, "B", x=-0.24, y=1.1)
    S.letter(axC[0], "C", x=-0.95, y=1.04)
    S.save(fig, "./paper_cell/figs/fig_classification")


if __name__ == "__main__":
    main()
