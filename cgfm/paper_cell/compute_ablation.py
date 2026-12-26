#
# Forecast-MAE differences for the ablation figure (paired subject-cluster bootstrap, as compare_models.py).
#
# Why re-computed here: eval_v2_*/model_comparison/forecast_vs_mJEPA.csv was written when only one mJEPA
# seed existed (n_seeds = 1); forecasts.npz now holds all 3 seeds, and the level-normalisation runs (mLN,
# eval_v2_*/levelnorm/forecasts_new.npz, same origins) were never included. Same logic as compare_models.py:
# group value = mean over seeds; 2000 subject bootstrap resamples (rng seed 0); two-sided p.
#
# Output: paper_cell/tables/abl_forecast_vs_<ref>_<test>.csv  (ref = Full and mJEPA)
#         paper_cell/tables/abl_horizon_curves_<test>.csv     (group-mean MAE per horizon + seed SD)
#
#   python paper_cell/compute_ablation.py
#
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
TAB = "./paper_cell/tables"
TESTS = {"PHAGEtest": "./eval_v2_PHAGEtest", "CGMacros": "./eval_v2_CGMacros"}
BASELINES = {"locf", "linear", "seasonal", "profile", "ar", "ridge", "flat"}
L = 96
HM = (np.arange(L) + 1) * 15
WINDOWS = {"0-1 h": (15, 60), "1-4 h": (75, 240), "4-24 h": (255, 1440), "24-h mean": (15, 1440)}
NB = 2000


def group_of(n):
    return re.sub(r"_s\d+$", "", n)


def main():
    os.makedirs(TAB, exist_ok=True)
    for test, d in TESTS.items():
        o = pd.read_csv(os.path.join(d, "origins.csv"))
        names, codes = np.unique(o.subject.astype(str).values, return_inverse=True)
        k = len(names)
        F = np.load(os.path.join(d, "forecasts.npz"))
        LN = np.load(os.path.join(d, "levelnorm", "forecasts_new.npz"))
        y = F["y"].astype(np.float32)
        src = {m: F for m in F.files if m != "y"}
        src.update({m: LN for m in LN.files})
        n_s = np.bincount(codes, minlength=k).astype(float)
        Ssum = {}
        for m, z in src.items():
            e = np.abs(z[m].astype(np.float32) - y)
            out = np.zeros((k, L)); np.add.at(out, codes, e); Ssum[m] = out
            print(f"  {test} {m}", flush=True)
        groups = {}
        for m in Ssum:
            groups.setdefault(m if m in BASELINES else group_of(m), []).append(m)
        rng = np.random.default_rng(0)
        W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(NB)]).astype(float)

        def curve(m, w=None):
            return Ssum[m].sum(0) / n_s.sum() if w is None else (w @ Ssum[m]) / (w @ n_s)[:, None]

        pt = {g: np.mean([curve(m) for m in ms], 0) for g, ms in groups.items()}
        bt = {g: np.mean([curve(m, W) for m in ms], 0) for g, ms in groups.items()}
        # curves
        rows = []
        for g, ms in groups.items():
            sd = np.std([curve(m) for m in ms], 0, ddof=1) if len(ms) > 1 else np.full(L, np.nan)
            lo, hi = np.percentile(bt[g], [2.5, 97.5], 0)
            for j in range(L):
                rows.append(dict(group=g, n_seeds=len(ms), horizon_min=HM[j], mae=pt[g][j], seed_sd=sd[j],
                                 ci_lo=lo[j], ci_hi=hi[j]))
        pd.DataFrame(rows).to_csv(os.path.join(TAB, f"abl_horizon_curves_{test}.csv"), index=False)
        for ref in ("Full", "mJEPA"):
            rows = []
            for g, ms in groups.items():
                for wn, (a, b) in WINDOWS.items():
                    sel = (HM >= a) & (HM <= b)
                    dpt = pt[g][sel].mean() - pt[ref][sel].mean()
                    dbt = bt[g][:, sel].mean(1) - bt[ref][:, sel].mean(1)
                    sg = [curve(m)[sel].mean() for m in ms]
                    sr = [curve(m)[sel].mean() for m in groups[ref]]
                    rows.append(dict(test=test, ref=ref, group=g, n_seeds=len(ms), window=wn,
                                     mae=pt[g][sel].mean(), mae_ref=pt[ref][sel].mean(), diff=dpt,
                                     ci_lo=np.percentile(dbt, 2.5), ci_hi=np.percentile(dbt, 97.5),
                                     p_boot=1.0 if g == ref else min(1.0, 2 * min((dbt <= 0).mean(), (dbt >= 0).mean())),
                                     seed_sd=np.std(sg, ddof=1) if len(sg) > 1 else np.nan,
                                     ref_seed_sd=np.std(sr, ddof=1)))
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(TAB, f"abl_forecast_vs_{ref}_{test}.csv"), index=False)
            print(df[df.window == "24-h mean"].round(3).to_string())


if __name__ == "__main__":
    main()
