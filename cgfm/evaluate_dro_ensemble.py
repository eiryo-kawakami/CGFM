#
# Group-robust (distributionally robust) ensemble weights: the PHAGE validation subjects are split into
# sub-populations, and the weight curve is chosen to do well in the WORST one, not just on average.
# Everything is still fitted on the PHAGE validation set only.
#
# Sub-populations (subject-level, tertiles of each covariate computed from the person's validation origins):
#   mean glucose, glucose CV, recording span (days)        -> 9 overlapping groups
# Regret of group g at weight w and horizon h:  r_g(w,h) = MAE_g(w,h) - min_w' MAE_g(w',h)
# Objectives (lower = better; all in mg/dL, so they can serve as the online prior):
#   avg        MAE_all(w,h)                                   (= previous "global_val")
#   dro        MAE_all(w,h) + max_g r_g(w,h)                  (worst covariate group)
#   cvar       MAE_all(w,h) + mean of the worst 25% SUBJECT regrets  (every subject its own group)
# For each objective: global weights (argmin, smoothed) and the per-person online weights with that objective
# as the prior (n0 chosen on validation by the same objective's worst-group value).
#
#   python evaluate_dro_ensemble.py --partners ar profile
#   python evaluate_dro_ensemble.py --partners chronos2_672
#
import os
import argparse

import numpy as np
import pandas as pd

import evaluate_simple_ensemble3 as E3
from evaluate_horizon_curve import subject_sums, boot, REPORT_H

N0_GRID = [10, 30, 100, 300]


def subject_grid(D):
    """per-subject sum of |error| for every simplex point: [G, S, H], counts [S]."""
    us, inv = np.unique(D["subj"], return_inverse=True)
    S = np.zeros((len(E3.SIMPLEX), len(us), D["Y"].shape[1]))
    for gi, g in enumerate(E3.SIMPLEX):
        np.add.at(S[gi], inv, np.abs(np.tensordot(g, D["M"], 1) - D["Y"]))
    return S, np.bincount(inv), us


def covariate_groups(d, us):
    o = pd.read_csv(os.path.join(d, "origins.csv"))
    o["t"] = pd.to_datetime(o.origin_time)
    g = o.groupby("subject").agg(m=("last_glucose", "mean"), s=("last_glucose", "std"),
                                 t0=("t", "min"), t1=("t", "max")).loc[us]
    cov = {"mean glucose": g.m.values, "CV": (g.s.fillna(0) / g.m).values,
           "span days": ((g.t1 - g.t0).dt.total_seconds() / 86400).values}
    groups = {}
    for name, v in cov.items():
        r = pd.Series(v).rank(method="first").values           # tertiles by rank: equal-size, never empty
        b = np.minimum((3 * (r - 1) / len(v)).astype(int), 2)
        for k, lab in enumerate(("low", "mid", "high")):
            groups[f"{name} {lab}"] = b == k
    if any(m.sum() < 10 for m in groups.values()):
        raise RuntimeError("a covariate group has < 10 subjects")
    return groups


def objectives(S, n, groups):
    tot = S.sum(1) / n.sum()                                                    # [G, H]
    gm = {k: S[:, m].sum(1) / n[m].sum() for k, m in groups.items()}            # [G, H] each
    reg = np.stack([v - v.min(0, keepdims=True) for v in gm.values()])          # [K, G, H]
    sm = S / n[None, :, None]                                                   # subject MAE [G, S, H]
    sreg = sm - sm.min(0, keepdims=True)
    k = max(1, int(round(0.25 * len(n))))
    cv = -np.sort(-sreg, axis=1)[:, :k].mean(1)                                 # [G, H]
    return {"avg": tot, "dro": tot + reg.max(0), "cvar": tot + cv}, reg


def worst_group_regret(P, D, groups_mask_by_subject, us):
    """worst covariate-group MAE regret vs the avg-optimal ensemble is not available on test; on validation we
    report the worst group's MAE (all horizons) for n0 selection."""
    AE = np.abs(P - D["Y"]).mean(1)
    sidx = {s: i for i, s in enumerate(us)}
    si = np.array([sidx[s] for s in D["subj"]])
    return max(AE[m[si]].mean() for m in groups_mask_by_subject.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partners", nargs="+", default=["ar", "profile"])
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    E3.PARTNERS = a.partners
    E3.SIMPLEX = E3.simplex(len(a.partners) + 1, a.step)
    names = ["PHAGE-FM"] + a.partners
    tag = "+".join(a.partners)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    H_SHOW = [h * 15 for h in REPORT_H]

    V = E3.stack("./eval_v2_PHAGEval")
    S, n, us = subject_grid(V)
    groups = covariate_groups("./eval_v2_PHAGEval", us)
    print(f"partners {a.partners}; validation {len(us)} subjects, groups: " +
          ", ".join(f"{k}={int(m.sum())}" for k, m in groups.items()))
    OBJ, reg = objectives(S, n, groups)
    W, N0 = {}, {}
    for o, J in OBJ.items():
        wg = E3.smooth_w(E3.SIMPLEX[J.argmin(0)])
        W[o] = wg
        print(f"\n== {o}: global weights ({' / '.join(names)}) ==")
        print(pd.DataFrame(wg[[h - 1 for h in REPORT_H]], index=H_SHOW, columns=names).round(2).T.to_string())
        # n0 for the online variant: lowest worst-group validation MAE
        sc = {}
        for n0 in N0_GRID:
            sc[n0] = worst_group_regret(E3.comb(V["M"], E3.online(V, J, n0)), V, groups, us)
        N0[o] = min(sc, key=sc.get)
        print(f"   online n0 by worst-group validation MAE: {N0[o]}  ({ {k: round(v, 3) for k, v in sc.items()} })")
    # how much each objective costs on average and gains in the worst group on validation
    print("\n== validation: average MAE / worst-group MAE (all horizons) ==")
    for o in OBJ:
        P = E3.comb(V["M"], W[o])
        print(f"   global {o:5s}: {np.abs(P - V['Y']).mean():.3f} / {worst_group_regret(P, V, groups, us):.3f}")

    for d in ("./eval_v2_PHAGEtest", "./eval_v2_CGMacros"):
        D = E3.stack(d)
        C = E3.load(d, "chronos2_672")["C"]
        F = {"PHAGE-FM": D["M"][0], "Chronos-2": C}
        WO = {}
        for o in OBJ:
            F[f"global_{o}"] = E3.comb(D["M"], W[o])
            WO[o] = E3.online(D, OBJ[o], N0[o])
            F[f"online_{o}(n0={N0[o]})"] = E3.comb(D["M"], WO[o])
        Sd, nd, _ = subject_grid(D)
        F["oracle_test"] = E3.comb(D["M"], E3.smooth_w(E3.SIMPLEX[(Sd.sum(1) / nd.sum()).argmin(0)]))
        rows = []
        for m, P in F.items():
            AE = np.abs(P - D["Y"])
            rows.append(pd.Series(np.r_[AE[:, [h - 1 for h in REPORT_H]].mean(0), AE.mean()], index=H_SHOW + ["all_h"], name=m))
        tab = pd.DataFrame(rows)
        tab.to_csv(os.path.join(d, "tsfm", f"dro_ensemble_{tag}_mae.csv"))
        print(f"\n######## {d}  (partners {tag})\n" + tab.round(2).to_string())
        out = []
        for m in [k for k in F if k.startswith(("online_", "global_dro", "global_cvar"))]:
            for ref in ("PHAGE-FM", "Chronos-2", "online_avg(n0=%d)" % N0["avg"]):
                if m == ref:
                    continue
                Dd = np.abs(F[m] - D["Y"]) - np.abs(F[ref] - D["Y"])
                Ss, ns = subject_sums(Dd, D["subj"])
                lo, hi, _ = boot(Ss, ns, rng, a.n_boot)
                _, _, ta = boot(Ss.mean(1, keepdims=True), ns, rng, a.n_boot)
                la, ha = np.percentile(ta, [2.5, 97.5])
                cells = [f"{Dd[:, h - 1].mean():+.2f}{'*' if hi[h - 1] < 0 else ('+' if lo[h - 1] > 0 else '')}" for h in REPORT_H]
                cells.append(f"{Dd.mean():+.3f}{'*' if ha < 0 else ('+' if la > 0 else '')}")
                out.append(pd.Series(cells, index=H_SHOW + ["all_h"], name=f"{m} vs {ref}"))
        print("== A - B (* CI<0 = A better, + CI>0) ==\n" + pd.DataFrame(out).to_string())
        for o in OBJ:
            print(f"   mean online_{o} weights ({' / '.join(names)}) at 15m, 2h, 24h:",
                  [tuple(WO[o][:, h - 1].mean(0).round(2)) for h in (1, 8, 96)])


if __name__ == "__main__":
    main()
