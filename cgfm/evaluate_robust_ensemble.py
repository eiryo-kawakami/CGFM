#
# Shift-robust weighting for the PHAGE-FM (mJEPA 3-seed mean) + Chronos-2 (7-day context) ensemble.
# Nothing is tuned on a test set: every choice uses the PHAGE validation subjects (eval_v2_PHAGEval) only.
#
#   global_val    w(h) fitted on PHAGE validation (= evaluate_tsfm_ensemble.py "val-weighted")
#   fixed50       w = 0.5
#   shrink        0.5 + 0.5 * (w_val(h) - 0.5)                         (pre-specified, half-way to 50/50)
#   level         w(h | person's level), level = mean observed glucose over the 7 days before the origin,
#                 bins (0,100] (100,115] (115,140] (140,inf); fitted per bin on validation (falls back to
#                 the global curve when a bin has < MIN_BIN origins). Targets covariate shift in level.
#   online_n0     per-person, causal: at an origin, the person's own forecasts from earlier origins whose
#                 target at horizon h is already observed give realised |error| of every candidate w; the
#                 validation MAE curve acts as a prior worth n0 pseudo-origins:
#                     w_i(h) = argmin_w  [ sum_past |e_w(h)| + n0 * MAE_val(w, h) ] / (n_past + n0)
#                 n0 in N0_GRID; the primary n0 is the one with the lowest validation MAE (same procedure).
#   oracle_test   global w(h) fitted ON the test set itself (upper bound for a global weight; not a method)
# All weight curves are smoothed over horizons with a centred running mean of 5 steps.
#
#   python evaluate_robust_ensemble.py [--partner chronos2_672 | ar | profile | locf | ...]
#   --partner: any key of forecasts.npz (baselines) or tsfm/forecasts_tsfm.npz; "C" below is that partner.
#   ar / profile / locf need no training data (fitted per origin on the person's own history only).
#
import os
import argparse

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cgm_series import load_segments
from evaluate_horizon_curve import subject_sums, boot, REPORT_H

GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
LEVEL_BINS = [0, 100, 115, 140, 1000]
MIN_BIN = 1000
N0_GRID = [3, 10, 30, 100, 300]
DATA = {"eval_v2_PHAGEval": "../1_Dataset_Foundation_Fukui/dataset_6_Add",
        "eval_v2_PHAGEtest": "../1_Dataset_Foundation_Fukui/dataset_6_Add",
        "eval_v2_CGMacros": "../7_Dataset_Prediction_CGMacros/dataset_v2"}


def smooth(w, k=5):
    """centred running mean over the last axis (horizons)."""
    pad = [(0, 0)] * (w.ndim - 1) + [(k // 2, k // 2)]
    c = np.cumsum(np.pad(w, pad, mode="edge"), -1)
    c = np.concatenate([np.zeros_like(c[..., :1]), c], -1)
    return (c[..., k:] - c[..., :-k]) / k


def load(d, partner, ref="mJEPA", seg_cache={}):
    Z = dict(np.load(os.path.join(d, "forecasts.npz")))
    tp = os.path.join(d, "tsfm", "forecasts_tsfm.npz")
    T = dict(np.load(tp)) if os.path.exists(tp) else {}
    sp_ = os.path.join(d, "tsfm", "forecasts_simple.npz")        # license-free partners (train_ridge_long.py)
    if os.path.exists(sp_):
        T.update(dict(np.load(sp_)))
    o = pd.read_csv(os.path.join(d, "origins.csv"))
    sp = DATA[os.path.basename(os.path.normpath(d))]
    if sp not in seg_cache:
        seg_cache[sp] = load_segments(sp)
    segs = seg_cache[sp]
    by = {s["name"]: s for s in segs}
    lvl = np.array([np.nanmean(by[n]["g"][max(0, t - 672):t]) for n, t in zip(o.segment, o.origin_index)])
    P = np.mean([Z[k] for k in (ref, ref + "_s2", ref + "_s3")], 0)
    t_min = pd.to_datetime(o.origin_time).values.astype("datetime64[m]").astype(np.int64)
    return dict(Y=Z["y"], P=P, C={**Z, **T}[partner], subj=o.subject.values, lvl=lvl, t=t_min)


def mae_curve(D, idx=None):
    """MAE of every candidate w at every horizon: [grid, H]."""
    P, C, Y = (D[k] if idx is None else D[k][idx] for k in ("P", "C", "Y"))
    return np.stack([np.abs(w * P + (1 - w) * C - Y).mean(0) for w in GRID])


def level_bin(lvl):
    return np.clip(np.digitize(lvl, LEVEL_BINS[1:-1], right=True), 0, len(LEVEL_BINS) - 2)


def online_weights(D, prior, n0):
    """per-origin causal weights [N, H] from the person's own realised errors + validation prior."""
    N, H = D["Y"].shape
    W = np.empty((N, H))
    lag = (np.arange(H) + 1) * 15                                      # minutes until target h is observed
    for s in np.unique(D["subj"]):
        ii = np.where(D["subj"] == s)[0]
        ii = ii[np.argsort(D["t"][ii], kind="stable")]
        t = D["t"][ii]
        E = np.stack([np.abs(w * D["P"][ii] + (1 - w) * D["C"][ii] - D["Y"][ii]) for w in GRID])   # [G, n, H]
        cs = np.concatenate([np.zeros((len(GRID), 1, H)), np.cumsum(E, 1)], 1)                     # [G, n+1, H]
        # k[j, h] = number of earlier origins whose horizon-h target is observed at origin j
        k = np.stack([np.searchsorted(t, t - lag[h], side="right") for h in range(H)], 1)          # [n, H]
        past = np.take_along_axis(cs, np.broadcast_to(k[None], (len(GRID),) + k.shape), 1)        # [G, n, H]
        score = past + n0 * prior[:, None, :]
        W[ii] = GRID[score.argmin(0)]
    return smooth(W)


def weights(D, fit):
    """all methods' per-origin weight arrays [N, H] for data D, from validation fit."""
    N = len(D["Y"])
    out = {"fixed50": np.full((N, D["Y"].shape[1]), 0.5),
           "global_val": np.broadcast_to(fit["global"], (N, len(fit["global"]))),
           "shrink": np.broadcast_to(0.5 + 0.5 * (fit["global"] - 0.5), (N, len(fit["global"]))),
           "level": fit["level"][level_bin(D["lvl"])]}
    for n0 in N0_GRID:
        out[f"online_n0={n0}"] = online_weights(D, fit["prior"], n0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir", default="./eval_v2_PHAGEval")
    ap.add_argument("--test_dirs", nargs="+", default=["./eval_v2_PHAGEtest", "./eval_v2_CGMacros"])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--partner", default="chronos2_672")
    a = ap.parse_args()
    PN = {"chronos2_672": "Chronos-2"}.get(a.partner, a.partner)
    sfx = "" if a.partner == "chronos2_672" else "_" + a.partner
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    H_SHOW = [h * 15 for h in REPORT_H]

    V = load(a.val_dir, a.partner)
    prior = mae_curve(V)
    fit = {"prior": prior, "global": smooth(GRID[prior.argmin(0)])}
    b = level_bin(V["lvl"])
    lv = []
    for k in range(len(LEVEL_BINS) - 1):
        idx = np.where(b == k)[0]
        lv.append(smooth(GRID[mae_curve(V, idx).argmin(0)]) if len(idx) >= MIN_BIN else fit["global"])
        print(f"val level bin {LEVEL_BINS[k]}-{LEVEL_BINS[k + 1]}: {len(idx)} origins, "
              f"{len(np.unique(V['subj'][idx]))} subjects")
    fit["level"] = np.stack(lv)

    # choose the primary online n0 on validation (prior = validation curve, so this is in-sample for the
    # prior but causal per person; it tells us how much personal evidence helps at all)
    Wv = weights(V, fit)
    val_mae = {m: np.abs(w * V["P"] + (1 - w) * V["C"] - V["Y"]).mean() for m, w in Wv.items()}
    print("\n== validation MAE averaged over 96 horizons ==")
    print(pd.Series(val_mae).round(3).to_string())
    n0_best = min(N0_GRID, key=lambda n0: val_mae[f"online_n0={n0}"])
    print(f"primary online n0 (by validation) = {n0_best}")

    rows_w = []
    for k in range(len(LEVEL_BINS) - 1):
        rows_w.append(pd.Series(fit["level"][k], index=(np.arange(96) + 1) * 15, name=f"level {LEVEL_BINS[k]}-{LEVEL_BINS[k + 1]}"))
    rows_w.insert(0, pd.Series(fit["global"], index=(np.arange(96) + 1) * 15, name="global_val"))
    wt = pd.DataFrame(rows_w)
    print("\n== weight on PHAGE-FM ==")
    print(wt[H_SHOW].round(2).to_string())

    for d in a.test_dirs:
        D = load(d, a.partner)
        Wd = weights(D, fit)
        Wd["oracle_test"] = np.broadcast_to(smooth(GRID[mae_curve(D).argmin(0)]), D["Y"].shape)
        F = {"PHAGE-FM": D["P"], PN: D["C"]}
        F.update({f"ens_{m}": w * D["P"] + (1 - w) * D["C"] for m, w in Wd.items()})
        curve, prs = [], []
        for m, P in F.items():
            AE = np.abs(P - D["Y"])
            S, n = subject_sums(AE, D["subj"])
            lo, hi, _ = boot(S, n, rng, a.n_boot)
            for h in range(96):
                curve.append(dict(method=m, horizon_min=(h + 1) * 15, mae=AE[:, h].mean(), mae_lo=lo[h], mae_hi=hi[h]))
        curve = pd.DataFrame(curve)
        out = os.path.join(d, "tsfm"); curve.to_csv(os.path.join(out, f"robust_ensemble_curve{sfx}.csv"), index=False)
        methods = [m for m in F if m.startswith("ens_")]
        for m1 in methods:
            for m2 in ("PHAGE-FM", PN, "ens_fixed50", "ens_global_val"):
                if m1 == m2:
                    continue
                Dd = np.abs(F[m1] - D["Y"]) - np.abs(F[m2] - D["Y"])
                Sd, nd = subject_sums(Dd, D["subj"])
                lo, hi, tot = boot(Sd, nd, rng, a.n_boot)
                # all-horizon mean difference with its own bootstrap CI
                Sa = Sd.mean(1, keepdims=True); _, _, ta = boot(Sa, nd, rng, a.n_boot)
                for h in range(96):
                    prs.append(dict(method=m1, vs=m2, horizon_min=(h + 1) * 15, delta=Dd[:, h].mean(),
                                    ci_lo=lo[h], ci_hi=hi[h], all_h_delta=Dd.mean(), all_h_lo=np.percentile(ta, 2.5),
                                    all_h_hi=np.percentile(ta, 97.5)))
        prs = pd.DataFrame(prs)
        prs.to_csv(os.path.join(out, f"robust_ensemble_pairwise{sfx}.csv"), index=False)

        print(f"\n######## {d}: {len(D['Y'])} origins, {len(np.unique(D['subj']))} subjects")
        tab = curve.pivot(index="method", columns="horizon_min", values="mae").loc[list(F), H_SHOW]
        tab["all_h"] = curve.groupby("method").mae.mean().loc[list(F)]
        print(tab.round(2).to_string())
        for ref in (PN, "PHAGE-FM", "ens_global_val"):
            s = prs[(prs.vs == ref) & prs.horizon_min.isin(H_SHOW)].copy()
            s["cell"] = s.delta.round(2).astype(str) + np.where(s.ci_hi < 0, "*", np.where(s.ci_lo > 0, "+", ""))
            t = s.pivot(index="method", columns="horizon_min", values="cell")
            g = s.groupby("method").first()
            t["all_h"] = g.all_h_delta.round(3).astype(str) + np.where(g.all_h_hi < 0, "*", np.where(g.all_h_lo > 0, "+", ""))
            print(f"== method - {ref} (* CI<0 = method better, + CI>0) ==")
            print(t.loc[[m for m in methods if m != ref]].to_string())
        # the mean realised online weight, for interpretation
        wo = Wd[f"online_n0={n0_best}"]
        print(f"mean online(n0={n0_best}) weight on PHAGE-FM by level bin at 2h / 24h:")
        bb = level_bin(D["lvl"])
        for k in range(len(LEVEL_BINS) - 1):
            if (bb == k).any():
                print(f"  {LEVEL_BINS[k]}-{LEVEL_BINS[k + 1]}: n={int((bb == k).sum())}  "
                      f"{wo[bb == k, 7].mean():.2f} / {wo[bb == k, 95].mean():.2f}")

        hm = np.arange(1, 97) * 15
        fig, ax = plt.subplots(figsize=(7, 4.8))
        for m in ["PHAGE-FM", PN, "ens_fixed50", "ens_global_val", "ens_level",
                  f"ens_online_n0={n0_best}", "ens_oracle_test"]:
            c = curve[curve.method == m]
            ax.plot(hm, c.mae, ":" if m in (PN, "ens_oracle_test") else "-", lw=1.8, label=m)
        ax.set_xscale("log"); ax.set_xticks([15, 30, 60, 120, 240, 480, 1440])
        ax.set_xticklabels(["15m", "30m", "1h", "2h", "4h", "8h", "24h"]); ax.set_xlabel("forecast horizon")
        ax.set_ylabel("MAE (mg/dL)"); ax.legend(fontsize=7); ax.set_title(os.path.basename(os.path.normpath(d)))
        plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_robust_ensemble{sfx}.pdf")); plt.close()


if __name__ == "__main__":
    main()
