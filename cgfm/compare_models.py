#
# Model-vs-model comparisons for the ablation study (paired, subject-cluster bootstrap).
#
# Uses the files written by evaluate_horizon_curve.py (forecasts.npz, origins.csv,
# forecast_samples_midnight.npz). No model is run, so this works on a CPU-only machine.
#
#   python compare_models.py --eval_dir ./eval_v2_CGMacros --ref Full
#   python compare_models.py --eval_dir ./eval_v2_PHAGEtest --ref Full
#
# Seed replicates (<name>_s2, <name>_s3, ...) are pooled with <name> into one "group": the group's value
# is the mean over its seeds, and the spread over seeds is reported next to every difference, so a
# difference can be judged against seed-to-seed variability (the ablation runs have one seed each).
#
# (1) forecast MAE: every group minus the reference group, per horizon and per horizon window
#     (0-1 h, 1-4 h, 4-24 h, 24-h mean); 95% CI and two-sided p from resampling subjects.
# (2) next-day metrics (forecasts issued at 00:00): between-subject r, within-subject r and MAE of the
#     daily mean, SD, CV and TIR. Generative models use the sampled trajectories ("_gen", as in
#     evaluate_nextday_metrics.py); deterministic models use the point forecast.
#
# Outputs (in <eval_dir>/model_comparison/):
#   forecast_vs_<ref>.csv, nextday_vs_<ref>.csv, fig_forecast_vs_<ref>.pdf/png
#

import os
import re
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_nextday_metrics import day_metrics, stats_for

L = 96
WINDOWS = {"15 min": [15], "30 min": [30], "1 h": [60], "2 h": [120], "4 h": [240], "8 h": [480], "24 h": [1440],
           "0-1 h": list(range(15, 61, 15)), "1-4 h": list(range(75, 241, 15)),
           "4-24 h": list(range(255, 1441, 15)), "24-h mean": list(range(15, 1441, 15))}
NEXTDAY = [("mean", "Mean glucose"), ("sd", "SD"), ("cv", "CV"), ("tir", "TIR 70-180")]
BASELINES = {"locf", "linear", "seasonal", "profile", "ar", "ridge", "flat"}


def group_of(name):
    return re.sub(r"_s\d+$", "", name)


def subject_sums(err, codes, k):
    """per-subject sum over origins -> [k, L]"""
    out = np.zeros((k, err.shape[1]))
    np.add.at(out, codes, err)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--ref", default="Full", help="reference group (seed replicates are pooled)")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these groups (default: all models)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--no_nextday", action="store_true")
    a = ap.parse_args()
    out_dir = os.path.join(a.eval_dir, "model_comparison")
    os.makedirs(out_dir, exist_ok=True)

    o = pd.read_csv(os.path.join(a.eval_dir, "origins.csv"))
    subj_names, codes = np.unique(o.subject.astype(str).values, return_inverse=True)
    k = len(subj_names)
    F = np.load(os.path.join(a.eval_dir, "forecasts.npz"))
    y = F["y"].astype(np.float32)
    models = [m for m in F.files if m != "y" and m not in BASELINES]
    groups = {}
    for m in models:
        groups.setdefault(group_of(m), []).append(m)
    if a.only:
        groups = {g: v for g, v in groups.items() if g in set(a.only) | {a.ref}}
    if a.ref not in groups:
        raise SystemExit(f"reference {a.ref} not found; groups: {list(groups)}")
    print(f"{len(o)} origins, {k} subjects; groups: " + ", ".join(f"{g}({len(v)})" for g, v in groups.items()))

    # ------------------------------------------------------------------ (1) forecast MAE
    n_s = np.bincount(codes, minlength=k).astype(float)
    S = {}
    for g, ms in groups.items():
        for m in ms:                                  # one array at a time (memory)
            S[m] = subject_sums(np.abs(F[m].astype(np.float32) - y), codes, k)
    del y
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(a.n_boot)]).astype(float)

    def mae_curve(m, w=None):                         # -> [L] (point) or [B, L] (bootstrap)
        if w is None:
            return S[m].sum(0) / n_s.sum()
        return (w @ S[m]) / (w @ n_s)[:, None]

    def gmean(g, w=None):
        return np.mean([mae_curve(m, w) for m in groups[g]], 0)

    hmin = (np.arange(L) + 1) * 15
    widx = {wn: np.isin(hmin, hs) for wn, hs in WINDOWS.items()}
    ref_pt, ref_bt = gmean(a.ref), gmean(a.ref, W)
    rows, curves = [], {}
    for g in groups:
        pt, bt = gmean(g), gmean(g, W)
        curves[g] = (pt - ref_pt, np.percentile(bt - ref_bt, 2.5, 0), np.percentile(bt - ref_bt, 97.5, 0))
        for wn, sel in widx.items():
            d_pt = pt[sel].mean() - ref_pt[sel].mean()
            d_bt = bt[:, sel].mean(1) - ref_bt[:, sel].mean(1)
            seeds_g = [mae_curve(m)[sel].mean() for m in groups[g]]
            seeds_r = [mae_curve(m)[sel].mean() for m in groups[a.ref]]
            rows.append(dict(group=g, n_seeds=len(groups[g]), window=wn, mae=pt[sel].mean(),
                             mae_ref=ref_pt[sel].mean(), diff=d_pt,
                             ci_lo=np.percentile(d_bt, 2.5), ci_hi=np.percentile(d_bt, 97.5),
                             p_boot=min(1.0, 2 * min((d_bt <= 0).mean(), (d_bt >= 0).mean())),
                             seed_sd=np.std(seeds_g, ddof=1) if len(seeds_g) > 1 else np.nan,
                             ref_seed_sd=np.std(seeds_r, ddof=1) if len(seeds_r) > 1 else np.nan))
    fc = pd.DataFrame(rows)
    fc.to_csv(os.path.join(out_dir, f"forecast_vs_{a.ref}.csv"), index=False)

    pd.set_option("display.width", 250)
    show = ["15 min", "30 min", "1 h", "2 h", "4 h", "0-1 h", "1-4 h", "4-24 h", "24-h mean"]
    t = fc[fc.group != a.ref].copy()
    t["cell"] = t.apply(lambda r: f"{r['diff']:+.2f} [{r.ci_lo:+.2f},{r.ci_hi:+.2f}]" + ("*" if r.p_boot < 0.05 else ""), axis=1)
    print(f"\n== forecast MAE: group - {a.ref} (mg/dL; <0 = better than {a.ref}; * p<0.05) ==")
    print(t.pivot(index="group", columns="window", values="cell")[show].to_string())
    sd = fc[fc.group == a.ref].set_index("window").ref_seed_sd
    print(f"   seed SD of {a.ref}: " + ", ".join(f"{w} {sd[w]:.2f}" for w in show if w in sd and np.isfinite(sd[w])))

    # figure: difference curves with CI
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, g in enumerate([g for g in groups if g != a.ref]):
        d, lo, hi = curves[g]
        c = colors[j % 10]
        ax.plot(hmin, d, color=c, lw=1.4, label=g)
        ax.fill_between(hmin, lo, hi, color=c, alpha=0.12, lw=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_xticks([15, 30, 60, 120, 240, 480, 1440])
    ax.set_xticklabels(["15m", "30m", "1h", "2h", "4h", "8h", "24h"])
    ax.set_xlabel("forecast horizon"); ax.set_ylabel(f"MAE difference vs {a.ref} (mg/dL)")
    ax.set_title(f"Ablations: MAE minus {a.ref} (above 0 = worse than {a.ref}); 95% CI by subject bootstrap",
                 loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(out_dir, f"fig_forecast_vs_{a.ref}.{ext}"), dpi=200)
    plt.close()

    # ------------------------------------------------------------------ (2) next-day metrics
    sp = os.path.join(a.eval_dir, "forecast_samples_midnight.npz")
    if a.no_nextday:
        print("\nsaved to", out_dir); return
    minute = pd.to_datetime(o.origin_time).dt.minute.values
    sel = ((o.origin_hour == 0).values & (minute < 15))
    idx = np.where(sel)[0]
    Y = F["y"][idx]
    Mobs = day_metrics(Y)
    Z = dict(np.load(sp)) if os.path.exists(sp) else {}
    if Z:
        if not np.array_equal(Z.pop("origin_index"), idx):
            raise RuntimeError("sample file does not match the midnight origins in origins.csv")
    pred = {}                                         # member -> metric dict, and which kind was used
    kind = {}
    for g, ms in groups.items():
        for m in ms:
            if m in Z:
                per = [day_metrics(Z[m][:, j]) for j in range(Z[m].shape[1])]
                pred[m] = {q: np.nanmean(np.stack([d[q] for d in per]), 0) for q in per[0]}
                kind[g] = "sampled trajectories"
            else:
                pred[m] = day_metrics(F[m][idx])
                kind[g] = "point forecast"
    dsub = codes[idx]
    us = np.unique(dsub)
    by_s = {s: np.where(dsub == s)[0] for s in us}
    print(f"\nnext day: {len(idx)} days from {len(us)} subjects")

    QS = ("r_between", "r_within", "mae")

    def gstats(g, ii=None, sb=None):
        res = {}
        for q_m, _ in NEXTDAY:
            vals = [stats_for(Mobs[q_m][ii] if ii is not None else Mobs[q_m],
                              pred[m][q_m][ii] if ii is not None else pred[m][q_m],
                              sb if sb is not None else dsub) for m in groups[g]]
            for q in QS:
                res[(q_m, q)] = np.mean([v[q] for v in vals])
        return res

    point = {g: gstats(g) for g in groups}
    boot = {g: [] for g in groups}
    rng = np.random.default_rng(1)
    for b in range(a.n_boot):
        if b % 200 == 0:
            print(f"  bootstrap {b}/{a.n_boot}", end="\r", flush=True)
        pick = rng.choice(us, len(us), replace=True)
        ii = np.concatenate([by_s[s] for s in pick])
        sb = np.concatenate([np.full(len(by_s[s]), j) for j, s in enumerate(pick)])
        for g in groups:
            boot[g].append(gstats(g, ii, sb))
    rows = []
    for g in groups:
        for q_m, lab in NEXTDAY:
            for q in QS:
                d = np.array([bg[(q_m, q)] - br[(q_m, q)] for bg, br in zip(boot[g], boot[a.ref])])
                rows.append(dict(group=g, n_seeds=len(groups[g]), prediction=kind[g], metric=lab, quantity=q,
                                 value=point[g][(q_m, q)], value_ref=point[a.ref][(q_m, q)],
                                 diff=point[g][(q_m, q)] - point[a.ref][(q_m, q)],
                                 ci_lo=np.nanpercentile(d, 2.5), ci_hi=np.nanpercentile(d, 97.5),
                                 p_boot=min(1.0, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0)))))
    nd = pd.DataFrame(rows)
    nd.to_csv(os.path.join(out_dir, f"nextday_vs_{a.ref}.csv"), index=False)
    print()
    for q in QS:
        t = nd[(nd.quantity == q)].copy()
        t["cell"] = t.apply(lambda r: f"{r.value:.3f}" if r.group == a.ref else
                            f"{r['diff']:+.3f}" + ("*" if r.p_boot < 0.05 else ""), axis=1)
        print(f"\n== next day {q}: {a.ref} value, others as difference from {a.ref} (* p<0.05) ==")
        print(t.pivot(index="group", columns="metric", values="cell")[[lab for _, lab in NEXTDAY]].to_string())
    print("\nprediction used:", ", ".join(f"{g}: {v}" for g, v in kind.items()))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
