#
# Paper tables and figures for the CGFM ensemble.
#
# Primary method (no third-party model): CGFM (mJEPA 3-seed mean) + AR(8) + 7-day profile, per-person online weights
#   whose prior is the subject-CVaR objective fitted on the Japan-Fukui validation subjects (evaluate_dro_ensemble.py);
#   n0 chosen on validation by the worst covariate-group MAE.
# Reference: CGFM + Chronos-2 (third-party model), same weighting.
# Also shown: single models, simpler weightings of the same three members, and the test-fitted oracle (upper bound).
#
#   python make_paper_ensemble.py [--n_boot 2000]
#
# Output in ./paper_ensemble/:
#   table1_mae.csv / .tex          MAE per horizon (+ all-horizon mean with 95% subject-bootstrap CI)
#   table2_pairwise.csv / .tex     primary - comparator: difference [95% CI] per horizon, subject win rate
#   table3_weights.csv / .tex      validation prior weights and mean online weights on each test set
#   fig_ensemble_main.pdf/.png     MAE curves and paired differences (both test sets)
#   fig_ensemble_weights.pdf/.png  weight on each member vs horizon
#   forecasts_ensemble.npz         per test set: primary and reference ensemble forecasts
#
import os
import argparse

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import evaluate_simple_ensemble3 as E3
import evaluate_dro_ensemble as DRO
from evaluate_horizon_curve import subject_sums, boot, REPORT_H

OUT = "./paper_ensemble"
VAL = "./eval_v2_PHAGEval"
TESTS = {"Japan-Fukui test": "./eval_v2_PHAGEtest", "CGMacros": "./eval_v2_CGMacros"}
H_MIN = [h * 15 for h in REPORT_H]
H_LAB = ["15 min", "30 min", "1 h", "2 h", "4 h", "8 h", "12 h", "24 h"]
PRIMARY = "CGFM + AR + profile (online, CVaR prior)"
REFERENCE = "CGFM + Chronos-2 (online, CVaR prior)"
# validated default categorical palette (dataviz skill), fixed order
COL = {PRIMARY: "#2a78d6", "CGFM": "#eb6834", "Chronos-2": "#1baf7a", "AR(8)": "#eda100",
       "7-day profile": "#e87ba4", REFERENCE: "#6250d6"}


def setup(partners):
    E3.PARTNERS = partners
    E3.SIMPLEX = E3.simplex(len(partners) + 1, 0.05)


def fit_on_validation(partners):
    """the weighting of evaluate_dro_ensemble.py: avg and CVaR priors, global weights, n0 per objective."""
    setup(partners)
    V = E3.stack(VAL)
    S, n, us = DRO.subject_grid(V)
    groups = DRO.covariate_groups(VAL, us)
    OBJ, _ = DRO.objectives(S, n, groups)
    fit = {}
    for o in ("avg", "cvar"):
        J = OBJ[o]
        sc = {n0: DRO.worst_group_regret(E3.comb(V["M"], E3.online(V, J, n0)), V, groups, us) for n0 in DRO.N0_GRID}
        fit[o] = dict(prior=J, w=E3.smooth_w(E3.SIMPLEX[J.argmin(0)]), n0=min(sc, key=sc.get))
        print(f"  {'+'.join(partners)} {o}: n0 = {fit[o]['n0']}")
    return fit


def tex_table(df, path, caption, label, bold_min_rows=None):
    """booktabs LaTeX; bold the lowest value per column among bold_min_rows."""
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             " & ".join([""] + [str(c).replace("%", r"\%") for c in cols]) + r" \\", r"\midrule"]
    best = {}
    if bold_min_rows is not None:
        for c in cols:
            v = pd.to_numeric(df.loc[bold_min_rows, c], errors="coerce")
            best[c] = v.idxmin() if v.notna().any() else None
    for r, row in df.iterrows():
        if isinstance(r, str) and r.startswith("--"):
            lines.append(rf"\midrule \multicolumn{{{len(cols) + 1}}}{{l}}{{\emph{{{r[2:].strip()}}}}} \\")
            continue
        cells = []
        for c in cols:
            x = row[c]
            s = f"{x:.2f}" if isinstance(x, (float, np.floating)) else str(x)
            cells.append(rf"\textbf{{{s}}}" if best.get(c) == r else s)
        lines.append(" & ".join([str(r).replace("&", r"\&")] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)

    print("fitting weights on Japan-Fukui validation ...")
    FIT = {"lf": fit_on_validation(["ar", "profile"]), "ch": fit_on_validation(["chronos2_672"])}

    res, fc_out, wrows = {}, {}, []
    names_lf = ["CGFM", "AR(8)", "7-day profile"]
    for o in ("avg", "cvar"):                          # validation prior weights (global argmin, smoothed)
        for k, nm in enumerate(names_lf):
            for h in range(96):
                wrows.append(dict(source="validation prior", objective=o, member=nm, horizon_min=(h + 1) * 15,
                                  weight=FIT["lf"][o]["w"][h, k]))
    for ds, d in TESTS.items():
        setup(["ar", "profile"])
        D = E3.stack(d)
        f = FIT["lf"]
        W_on = {o: E3.online(D, f[o]["prior"], f[o]["n0"]) for o in ("avg", "cvar")}
        Sd, nd, _ = DRO.subject_grid(D)
        oracle = E3.comb(D["M"], E3.smooth_w(E3.SIMPLEX[(Sd.sum(1) / nd.sum()).argmin(0)]))
        F = {"AR(8)": D["M"][1], "7-day profile": D["M"][2], "CGFM": D["M"][0]}
        for nm, key in (("Chronos-2", "chronos2_672"), ("TimesFM-2.5", "timesfm25_672")):
            F[nm] = E3.load(d, key)["C"]
        F["CGFM + AR + profile (equal weights)"] = D["M"].mean(0)
        F["CGFM + AR + profile (validation weights)"] = E3.comb(D["M"], f["avg"]["w"])
        F["CGFM + AR + profile (online, average prior)"] = E3.comb(D["M"], W_on["avg"])
        F[PRIMARY] = E3.comb(D["M"], W_on["cvar"])
        for k, nm in enumerate(names_lf):
            for h in range(96):
                wrows.append(dict(source=f"online mean, {ds}", objective="cvar", member=nm,
                                  horizon_min=(h + 1) * 15, weight=W_on["cvar"][:, h, k].mean()))
        setup(["chronos2_672"])
        Dc = E3.stack(d)
        F[REFERENCE] = E3.comb(Dc["M"], E3.online(Dc, FIT["ch"]["cvar"]["prior"], FIT["ch"]["cvar"]["n0"]))
        F["Oracle: CGFM + AR + profile (global weights fitted on test)"] = oracle
        res[ds] = dict(Y=D["Y"], subj=D["subj"], F=F)
        fc_out[f"{ds}/primary"] = F[PRIMARY].astype(np.float32)
        fc_out[f"{ds}/reference_chronos"] = F[REFERENCE].astype(np.float32)
        print(f"{ds}: {len(D['Y'])} origins, {len(np.unique(D['subj']))} subjects")
    np.savez_compressed(os.path.join(OUT, "forecasts_ensemble.npz"), **fc_out)
    W = pd.DataFrame(wrows)

    # ---------- Table 1: MAE ----------
    groups = [("-- Single models", ["AR(8)", "7-day profile", "CGFM", "Chronos-2", "TimesFM-2.5"]),
              ("-- CGFM with simple personal rules (weights from Japan-Fukui validation only)",
               ["CGFM + AR + profile (equal weights)", "CGFM + AR + profile (validation weights)",
                "CGFM + AR + profile (online, average prior)", PRIMARY]),
              ("-- Reference", [REFERENCE, "Oracle: CGFM + AR + profile (global weights fitted on test)"])]
    t1, curves = [], []
    for ds, R in res.items():
        for m, P in R["F"].items():
            AE = np.abs(P - R["Y"])
            S, n = subject_sums(AE, R["subj"])
            lo, hi, _ = boot(S, n, rng, a.n_boot)
            _, _, ta = boot(S.mean(1, keepdims=True), n, rng, a.n_boot)
            la, ha = np.percentile(ta, [2.5, 97.5])
            row = dict(dataset=ds, method=m, **{f"mae_{h}min": AE[:, h // 15 - 1].mean() for h in H_MIN},
                       mae_all_h=AE.mean(), mae_all_h_lo=la, mae_all_h_hi=ha,
                       rmse_all_h=np.sqrt(((P - R["Y"]) ** 2).mean()))
            t1.append(row)
            for h in range(96):
                curves.append(dict(dataset=ds, method=m, horizon_min=(h + 1) * 15, mae=AE[:, h].mean(),
                                   lo=lo[h], hi=hi[h]))
    t1 = pd.DataFrame(t1)
    t1.to_csv(os.path.join(OUT, "table1_mae.csv"), index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(os.path.join(OUT, "curve_mae.csv"), index=False)
    for ds in TESTS:
        x = t1[t1.dataset == ds].set_index("method")
        tab = []
        for g, ms in groups:
            tab.append(pd.Series(name=g, dtype=object))
            for m in ms:
                r = x.loc[m]
                tab.append(pd.Series([r[f"mae_{h}min"] for h in H_MIN] +
                                     [f"{r.mae_all_h:.2f} [{r.mae_all_h_lo:.2f}, {r.mae_all_h_hi:.2f}]"],
                                     index=H_LAB + ["All (95% CI)"], name=m))
        tab = pd.DataFrame(tab).astype(object)
        print(f"\n== Table 1, {ds}: MAE (mg/dL) ==\n" + tab.fillna("").to_string())
        lf = [m for g, ms in groups[:2] for m in ms]
        tex_table(tab.fillna(""), os.path.join(OUT, f"table1_mae_{ds.replace(' ', '_')}.tex"),
                  f"Forecast MAE (mg/dL) on {ds} by horizon. All = mean over the 96 horizons (15 min to 24 h) "
                  "with a 95\\% subject-level bootstrap CI. Bold: lowest among single models and ensembles of CGFM with simple "
                  "personal rules. Ensemble weights are fitted on Japan-Fukui validation subjects only; the oracle is an "
                  "upper bound that fits the weights on the test set.",
                  f"tab:ens_mae_{ds.split()[0].lower()}", bold_min_rows=lf)

    # ---------- Table 2: paired differences ----------
    comps = ["CGFM", "Chronos-2", "TimesFM-2.5", "AR(8)", "7-day profile",
             "CGFM + AR + profile (online, average prior)", REFERENCE]
    t2, pair_curves = [], []
    for ds, R in res.items():
        tex = []
        for ref in comps:
            Dd = np.abs(R["F"][PRIMARY] - R["Y"]) - np.abs(R["F"][ref] - R["Y"])
            S, n = subject_sums(Dd, R["subj"])
            lo, hi, _ = boot(S, n, rng, a.n_boot)
            _, _, ta = boot(S.mean(1, keepdims=True), n, rng, a.n_boot)
            la, ha = np.percentile(ta, [2.5, 97.5])
            S1, _ = subject_sums(np.abs(R["F"][PRIMARY] - R["Y"]), R["subj"])
            S2, _ = subject_sums(np.abs(R["F"][ref] - R["Y"]), R["subj"])
            win_all = (S1.sum(1) < S2.sum(1)).mean()
            for h in range(96):
                pair_curves.append(dict(dataset=ds, vs=ref, horizon_min=(h + 1) * 15, delta=Dd[:, h].mean(),
                                        lo=lo[h], hi=hi[h]))
            row = dict(dataset=ds, vs=ref)
            cells = []
            for h, lab in zip(REPORT_H, H_LAB):
                row.update({f"d_{lab}": Dd[:, h - 1].mean(), f"lo_{lab}": lo[h - 1], f"hi_{lab}": hi[h - 1]})
                sig = "*" if hi[h - 1] < 0 else ("\\dagger" if lo[h - 1] > 0 else "")
                cells.append(f"${Dd[:, h - 1].mean():+.2f}^{{{sig}}}$" if sig else f"${Dd[:, h - 1].mean():+.2f}$")
            row.update(d_all=Dd.mean(), lo_all=la, hi_all=ha, subject_win_rate_all=win_all)
            t2.append(row)
            sig = "*" if ha < 0 else ("\\dagger" if la > 0 else "")
            cells.append(f"${Dd.mean():+.2f}^{{{sig}}}$ [{la:+.2f}, {ha:+.2f}]" if sig
                         else f"${Dd.mean():+.2f}$ [{la:+.2f}, {ha:+.2f}]")
            cells.append(f"{100 * win_all:.0f}\\%")
            tex.append(pd.Series(cells, index=H_LAB + ["All [95% CI]", "Win"], name=ref))
        tex_table(pd.DataFrame(tex), os.path.join(OUT, f"table2_pairwise_{ds.replace(' ', '_')}.tex"),
                  f"Paired MAE difference (mg/dL) on {ds}: primary ensemble (CGFM + AR(8) + 7-day profile) minus each comparator "
                  "(negative = primary better). * 95\\% subject-level bootstrap CI below 0; $\\dagger$ above 0. "
                  "Win = share of subjects with lower all-horizon MAE under the primary ensemble.",
                  f"tab:ens_pair_{ds.split()[0].lower()}")
    t2 = pd.DataFrame(t2)
    t2.to_csv(os.path.join(OUT, "table2_pairwise.csv"), index=False)
    pc = pd.DataFrame(pair_curves)
    pc.to_csv(os.path.join(OUT, "curve_pairwise.csv"), index=False)
    show = t2[["dataset", "vs"] + [f"d_{l}" for l in H_LAB] + ["d_all", "lo_all", "hi_all", "subject_win_rate_all"]]
    print("\n== Table 2: primary - comparator ==\n" + show.round(3).to_string(index=False))

    # ---------- Table 3: weights ----------
    W.to_csv(os.path.join(OUT, "table3_weights_all_h.csv"), index=False)
    sel = W[W.horizon_min.isin(H_MIN) & ((W.objective == "cvar") | (W.source == "validation prior"))].copy()
    sel["row"] = sel.source + " (" + sel.objective + ")"
    t3 = sel.pivot_table(index=["row", "member"], columns="horizon_min", values="weight", sort=False)
    t3.columns = H_LAB
    t3.to_csv(os.path.join(OUT, "table3_weights.csv"))
    print("\n== Table 3: weights ==\n" + t3.round(2).to_string())
    t3t = t3.copy(); t3t.index = [f"{r}: {m}" for r, m in t3.index]
    tex_table(t3t, os.path.join(OUT, "table3_weights.tex"),
              "Weight on each member of the ensemble of CGFM with simple personal rules by horizon. Validation prior = weights "
              "minimising the objective on Japan-Fukui validation subjects (average MAE, or average MAE plus the mean "
              "regret of the worst 25\\% of subjects (CVaR)). Online mean = per-person online weights with the CVaR "
              "prior, averaged over origins of each test set.", "tab:ens_weights")

    # ---------- Figure 1 ----------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    hm = np.arange(1, 97) * 15
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    show_m = [("AR(8)", ":"), ("7-day profile", ":"), ("Chronos-2", "--"), ("CGFM", "-"),
              (REFERENCE, "--"), (PRIMARY, "-")]
    for j, ds in enumerate(TESTS):
        c = curves[curves.dataset == ds]
        for m, ls in show_m:
            cm = c[c.method == m]
            ax[0, j].plot(hm, cm.mae, ls, lw=2.2 if m == PRIMARY else 1.6, color=COL[m], label=m)
        ax[0, j].set_title(ds, loc="left", fontweight="bold")
        ax[0, j].set_ylabel("MAE (mg/dL)")
        ymax = c[c.method.isin([m for m, _ in show_m])].mae.max()
        ax[0, j].set_ylim(0, ymax * 1.05)
        p = pc[pc.dataset == ds]
        for ref in ("CGFM", "Chronos-2"):
            pr = p[p.vs == ref]
            ax[1, j].plot(hm, pr.delta, color=COL[ref], lw=1.8, label=f"primary − {ref}")
            ax[1, j].fill_between(hm, pr.lo, pr.hi, color=COL[ref], alpha=0.18, lw=0)
        ax[1, j].axhline(0, color="#555", lw=0.8)
        ax[1, j].set_ylabel("MAE difference (mg/dL)\n< 0: primary ensemble better")
        ax[1, j].set_xlabel("Forecast horizon")
    for x_ in ax.ravel():
        x_.set_xscale("log"); x_.set_xticks([15, 30, 60, 120, 240, 480, 720, 1440])
        x_.set_xticklabels(H_LAB); x_.grid(alpha=0.25, lw=0.5)
    ax[0, 0].legend(fontsize=7.5, frameon=False, loc="lower right")
    ax[1, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
    for j, lab in enumerate("abcd"):
        ax.ravel()[j].text(-0.12, 1.04, lab, transform=ax.ravel()[j].transAxes, fontweight="bold", fontsize=11)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(OUT, f"fig_ensemble_main.{ext}"), dpi=200)
    plt.close()

    # ---------- Figure 2: weights ----------
    srcs = [("validation prior", "avg", "Validation prior: average MAE"),
            ("validation prior", "cvar", "Validation prior: CVaR (used)"),
            ("online mean, Japan-Fukui test", "cvar", "Online weights, Japan-Fukui test (mean)"),
            ("online mean, CGMacros", "cvar", "Online weights, CGMacros (mean)")]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    mc = {"CGFM": COL["CGFM"], "AR(8)": COL["AR(8)"], "7-day profile": COL["7-day profile"]}
    for i, (s, o, title) in enumerate(srcs):
        w = W[(W.source == s) & (W.objective == o)]
        ys = [w[w.member == m].sort_values("horizon_min").weight.values for m in names_lf]
        ax[i].stackplot(hm, ys, colors=[mc[m] for m in names_lf], labels=names_lf,
                        edgecolor="white", linewidth=0.6)
        ax[i].set_title(title, fontsize=9, loc="left"); ax[i].set_xscale("log")
        ax[i].set_xticks([15, 60, 240, 1440]); ax[i].set_xticklabels(["15 min", "1 h", "4 h", "24 h"])
        ax[i].set_xlim(15, 1440); ax[i].set_ylim(0, 1); ax[i].set_xlabel("Forecast horizon")
    ax[0].set_ylabel("Weight")
    ax[-1].legend(fontsize=7.5, frameon=False, loc="lower right")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(OUT, f"fig_ensemble_weights.{ext}"), dpi=200)
    plt.close()
    print(f"\nwritten to {OUT}/")


if __name__ == "__main__":
    main()
