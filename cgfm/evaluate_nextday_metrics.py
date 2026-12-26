#
# Next-day glycaemic metrics: can a forecaster tell whether TOMORROW will be better or worse
# than usual FOR THIS PERSON?  (within-subject evaluation)
#
# Uses the output of evaluate_horizon_curve.py (forecasts.npz + origins.csv) and keeps the
# forecasts issued at midnight (origin_hour == 0), i.e. "today 00:00-24:00 -> tomorrow 00:00-24:00".
#
# For every method and day the following daily metrics are computed on the forecast and on the
# observed day: mean glucose, SD, CV, TIR 70-180, TBR <70, TAR >180, GMI.
# Definitions follow the iglu R package (used by GluFormer): SD = sample standard deviation (n-1)
# of the 96 readings of the day, CV = 100 * SD / mean, GMI = 3.31 + 0.02392 * mean.
#
#   between-subject r : plain Pearson r over all days (dominated by differences between people;
#                       this is what earlier foundation-model papers report)
#   within-subject r  : Pearson r after removing each person's own mean of the observed and of the
#                       forecast metric (does the forecast track day-to-day changes in that person?)
#   direction accuracy: share of days where the forecast correctly says "above / below this person's
#                       usual level" (ties excluded)
#   MAE               : absolute error of the daily metric
# 95% CIs and differences between methods: subject-cluster bootstrap (resampling people).
#
# Usage:  python evaluate_nextday_metrics.py --eval_dir ./eval_horizon_CGMacros_A1 \
#             --reference seasonal --reference profile
#   (seasonal = "same as yesterday", profile = mean of all earlier days; flat = yesterday's mean)
#

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = [("mean", "Mean glucose"), ("sd", "SD"), ("cv", "CV"), ("tir", "TIR 70-180"),
           ("tbr", "TBR <70"), ("tar", "TAR >180"), ("gmi", "GMI"),
           ("rough", "Mean |15-min change|"), ("slow_sd", "SD of 2-h moving average")]


def day_metrics(x):
    x = np.asarray(x, dtype=float)
    m = x.mean(1)
    sd = x.std(1, ddof=1)          # sample SD (n-1), same as iglu::sd_glu used by GluFormer
    k = np.ones(8) / 8                                             # 2-h moving average (meal-scale variability)
    ma = np.stack([np.convolve(r, k, "valid") for r in x])
    return {"mean": m, "sd": sd, "cv": 100 * sd / m,
            "tir": 100 * ((x >= 70) & (x <= 180)).mean(1), "tbr": 100 * (x < 70).mean(1),
            "tar": 100 * (x > 180).mean(1), "gmi": 3.31 + 0.02392 * m,
            "rough": np.abs(np.diff(x, axis=1)).mean(1),           # high-frequency roughness
            "slow_sd": ma.std(1, ddof=1)}


def demean(v, subj):
    """v minus the mean of its subject (subj: integer codes 0..K-1, fast)."""
    subj = np.asarray(subj)
    if subj.dtype.kind not in "iu":
        subj = np.unique(subj, return_inverse=True)[1]
    k = subj.max() + 1
    m = np.bincount(subj, weights=v, minlength=k) / np.maximum(np.bincount(subj, minlength=k), 1)
    return v - m[subj]


def stats_for(obs, pred, subj):
    """r_between, r_within, direction accuracy, MAE (point estimates)."""
    ok = np.isfinite(obs) & np.isfinite(pred)
    obs, pred, subj = obs[ok], pred[ok], subj[ok]
    out = {}
    out["r_between"] = np.corrcoef(obs, pred)[0, 1] if obs.std() > 0 and pred.std() > 0 else np.nan
    do, dp = demean(obs, subj), demean(pred, subj)
    out["r_within"] = np.corrcoef(do, dp)[0, 1] if do.std() > 1e-9 and dp.std() > 1e-9 else np.nan
    sgn = (np.abs(do) > 1e-9) & (np.abs(dp) > 1e-9)
    out["direction_acc"] = (np.sign(do[sgn]) == np.sign(dp[sgn])).mean() if sgn.any() else np.nan
    out["mae"] = np.abs(obs - pred).mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--reference", action="append", default=None,
                    help="reference methods for paired comparisons (default: seasonal, profile)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()
    out_dir = a.out_dir or os.path.join(a.eval_dir, "nextday_metrics")
    os.makedirs(out_dir, exist_ok=True)
    refs = a.reference or ["seasonal", "profile"]

    F = dict(np.load(os.path.join(a.eval_dir, "forecasts.npz")))
    o = pd.read_csv(os.path.join(a.eval_dir, "origins.csv"))
    # midnight = first origin of the day (00:00-00:14), the same rule evaluate_horizon_curve.py uses for the
    # saved sample trajectories. (origin_hour == 0 alone would also keep 00:15, 00:30, 00:45 when the sensor
    # clock is not on the quarter hour, as with Libre data.)
    minute = pd.to_datetime(o.origin_time).dt.minute.values
    sel = ((o.origin_hour == 0).values & (minute < 15))
    Y = F.pop("y")[sel]
    F = {k: v[sel] for k, v in F.items()}
    F["flat"] = np.repeat(F["seasonal"].mean(1, keepdims=True), Y.shape[1], 1)   # yesterday's mean
    for drop in ("linear", "locf"):            # not meaningful for a 24-h-ahead daily summary
        F.pop(drop, None)
    subj = o.subject.values[sel]
    us = np.unique(subj)
    methods = list(F)
    print(f"midnight forecasts: {len(Y)} days from {len(us)} subjects; methods: {methods}")

    M_obs = day_metrics(Y)
    M_pred = {m: day_metrics(F[m]) for m in methods}

    # generative models: metrics computed on each sampled trajectory, then averaged over samples
    # (as GluFormer averages metrics over generated days). Shown as "<model>_gen".
    sp = os.path.join(a.eval_dir, "forecast_samples_midnight.npz")
    if os.path.exists(sp):
        Z = dict(np.load(sp))
        oi = Z.pop("origin_index")
        if not np.array_equal(oi, np.where(sel)[0]):
            raise RuntimeError("sample file does not match the midnight origins in origins.csv")
        for m, S in Z.items():
            per = [day_metrics(S[:, j]) for j in range(S.shape[1])]
            M_pred[m + "_gen"] = {k: np.nanmean(np.stack([d[k] for d in per]), 0) for k in per[0]}
            methods.append(m + "_gen")
            print(f"  {m}_gen: daily metrics averaged over {S.shape[1]} sampled trajectories")

    # point estimates
    rows = []
    for k, lab in METRICS:
        for m in methods:
            rows.append(dict(metric=lab, method=m, **stats_for(M_obs[k], M_pred[m][k], subj)))
    point = pd.DataFrame(rows)

    # subject-cluster bootstrap
    rng = np.random.default_rng(0)
    idx_by_s = {s: np.where(subj == s)[0] for s in us}
    print(f"bootstrap: {a.n_boot} resamples x {len(METRICS)} metrics x {len(methods)} methods", flush=True)
    boot = {(k, m, q): [] for k, _ in METRICS for m in methods for q in ("r_within", "direction_acc", "mae", "r_between")}
    for b in range(a.n_boot):
        if b % 100 == 0:
            print(f"  bootstrap {b}/{a.n_boot}", end="\r", flush=True)
        pick = rng.choice(us, len(us), replace=True)
        ii = np.concatenate([idx_by_s[s] for s in pick])
        sb = np.concatenate([np.full(len(idx_by_s[s]), j) for j, s in enumerate(pick)])   # resampled ids (int)
        for k, _ in METRICS:
            for m in methods:
                st = stats_for(M_obs[k][ii], M_pred[m][k][ii], sb)
                for q in boot_q(st):
                    boot[(k, m, q)].append(st[q])
    ci = []
    for k, lab in METRICS:
        for m in methods:
            r = {"metric": lab, "method": m}
            for q in ("r_between", "r_within", "direction_acc", "mae"):
                v = np.array(boot[(k, m, q)], dtype=float)
                r[q + "_lo"], r[q + "_hi"] = np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)
            ci.append(r)
    table = point.merge(pd.DataFrame(ci), on=["metric", "method"])
    table.to_csv(os.path.join(out_dir, "nextday_metrics_summary.csv"), index=False)

    # paired differences: each model vs each reference (within-subject r and MAE)
    models = [m for m in methods if m not in ("seasonal", "profile", "flat", "ar", "ridge")]
    # (point forecasts of generative models are the mean over trajectories; "_gen" uses the trajectories)
    pr = []
    for k, lab in METRICS:
        for m in models:
            for ref in refs:
                for q in ("r_within", "direction_acc", "mae"):
                    d = np.array(boot[(k, m, q)], float) - np.array(boot[(k, ref, q)], float)
                    est = point[(point.metric == lab) & (point.method == m)][q].item() - \
                        point[(point.metric == lab) & (point.method == ref)][q].item()
                    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
                    pr.append(dict(metric=lab, model=m, reference=ref, quantity=q, diff=est,
                                   ci_lo=np.nanpercentile(d, 2.5), ci_hi=np.nanpercentile(d, 97.5), p_boot=p))
    paired = pd.DataFrame(pr)
    paired.to_csv(os.path.join(out_dir, "nextday_metrics_paired.csv"), index=False)

    # figure: within-subject r with CI per metric and method
    show = [m for m in methods if m in models + ["seasonal", "profile", "flat", "ar", "ridge"]]
    # realism of sampled trajectories: mean over days of roughness and slow SD, relative to observed
    real = []
    for m in methods:
        real.append(dict(method=m, rough_ratio=np.nanmean(M_pred[m]["rough"]) / np.nanmean(M_obs["rough"]),
                         slow_sd_ratio=np.nanmean(M_pred[m]["slow_sd"]) / np.nanmean(M_obs["slow_sd"]),
                         sd_ratio=np.nanmean(M_pred[m]["sd"]) / np.nanmean(M_obs["sd"])))
    real = pd.DataFrame(real); real.to_csv(os.path.join(out_dir, "trajectory_realism.csv"), index=False)
    print("\n== trajectory realism (forecast / observed; 1 = realistic) ==")
    print(real.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(13, 4.2))
    w = 0.8 / len(show)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, m in enumerate(show):
        t = table[table.method == m].set_index("metric").loc[[lab for _, lab in METRICS]]
        x = np.arange(len(METRICS)) + (j - (len(show) - 1) / 2) * w
        ax.bar(x, t.r_within, w, color=colors[j % 10], label=m)
        ax.errorbar(x, t.r_within, yerr=[t.r_within - t.r_within_lo, t.r_within_hi - t.r_within],
                    fmt="none", ecolor="0.3", lw=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(METRICS))); ax.set_xticklabels([lab for _, lab in METRICS])
    ax.set_ylabel("within-subject r (forecast vs observed)")
    ax.set_title("Next-day metrics: tracking day-to-day changes within each person", loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(out_dir, f"fig_nextday_within_r.{ext}"), dpi=200)
    plt.close()

    pd.set_option("display.width", 220)
    print("\n== within-subject r (95% CI) ==")
    t = table.copy()
    t["r_within (CI)"] = t.apply(lambda r: f"{r.r_within:.2f} ({r.r_within_lo:.2f}, {r.r_within_hi:.2f})", axis=1)
    print(t.pivot(index="metric", columns="method", values="r_within (CI)")[show].to_string())
    print("\n== between-subject r ==")
    print(table.pivot(index="metric", columns="method", values="r_between")[show].round(2).to_string())
    print("\n== direction accuracy ==")
    print(table.pivot(index="metric", columns="method", values="direction_acc")[show].round(2).to_string())
    print("\n== paired: model - reference (within-subject r) ==")
    print(paired[paired.quantity == "r_within"].round(3).to_string(index=False))
    print("\nsaved to", out_dir)


def boot_q(st):
    return ("r_between", "r_within", "direction_acc", "mae")


if __name__ == "__main__":
    main()
