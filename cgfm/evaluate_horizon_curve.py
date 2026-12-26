#
# Up to which forecast horizon does a model beat naive / classical forecasts?
#
# Rolling-origin evaluation:
#   * continuous 15-min series (CGMacros day pairs are stitched; PHAGE csv / segment H5 also work)
#   * forecast origins every --origin_step points (default 4 = every hour)
#   * at each origin t: each model gets its own context (ckpt["ctx"], exp11 = 96) and forecasts t..t+95
#   * an origin is used only if max(48 h, longest context) before t and the 24 h after t are observed,
#     so every method is evaluated on exactly the same origins
#
# Models (any number):
#   --model NAME=PATH            one checkpoint (exp11 or train_rolling.py output)
#   --cv_model NAME=P1,P2,...    K-fold checkpoints from train_rolling.py --n_folds K; each origin is
#                                forecast by the fold whose test_subjects contain its subject
#   --model_ckpt PATH            (old interface) = --model model=PATH
# Restrict evaluation to held-out subjects of a checkpoint (e.g. PHAGE test subjects):
#   --eval_subjects_from PATH [--eval_split test|val]
#
# Baselines
#   locf      last observation carried forward
#   linear    linear extrapolation of the last 30 min slope (clipped 40-400)
#   seasonal  same clock time on the previous day ("前日そのまま")
#   profile   mean of all earlier days of the series at the same clock time
#   ar        AR(8) fitted per origin on the preceding 7 days of the same series, iterated
#   ridge     direct multi-horizon Ridge on the last 6 h + time of day, subject-level 5-fold CV
#
# Usage (JST machine):
#   python evaluate_horizon_curve.py --sample_path ../7_Dataset_Prediction_CGMacros/dataset_v2 \
#       --model exp11=./exp/exp11/best_model.pth --model roll=./exp/roll_huber_hw/best_model.pth \
#       --save_path ./eval_horizon_CGMacros
#

import os
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_rolling import build_from_state_dict
from model_v2 import build_v2
from cgm_series import (L, load_segments, time_of_day_features, valid_origins, personal_profile,
                        hourly_patch_stats, long_context, meal_context, excursion_table, excursion_tokens)

BASELINES = ["locf", "linear", "seasonal", "profile", "ar", "ridge"]
REPORT_H = [1, 2, 4, 8, 16, 32, 48, 96]          # steps of 15 min


# ---------------------------------------------------------------- baselines
def fc_naive(g, t):
    x = g[:t]
    last = x[-1]
    locf = np.full(L, last)
    slope = (x[-1] - x[-3]) / 2.0
    linear = np.clip(last + slope * np.arange(1, L + 1), 40, 400)
    seasonal = x[t - L:t].copy()
    n_prev = t // L
    prof = np.empty(L)
    for h in range(L):
        idx = t + h - L * np.arange(1, n_prev + 2)
        idx = idx[(idx >= 0) & (idx < t)]
        v = x[idx]
        prof[h] = np.nanmean(v) if np.isfinite(v).any() else last
    return locf, linear, seasonal, prof


def fc_ar(g, t, p=8, max_hist=7 * L):
    x = g[max(0, t - max_hist):t]
    W = np.lib.stride_tricks.sliding_window_view(x, p + 1)
    W = W[np.isfinite(W).all(1)]
    if len(W) < 4 * p:
        return np.full(L, x[-1])
    A = np.c_[np.ones(len(W)), W[:, :p][:, ::-1]]
    coef = np.linalg.lstsq(A, W[:, p], rcond=None)[0]
    hist = list(x[-p:])
    out = []
    for _ in range(L):
        nxt = float(np.clip(coef[0] + np.dot(coef[1:], hist[::-1][:p]), 40, 400))
        out.append(nxt); hist = (hist + [nxt])[-p:]
    return np.asarray(out)


def fc_ridge(segs, origins, subj_arr, n_folds=5, n_lag=24):
    X, Y, last = [], [], []
    for k, t in origins:
        g, tf = segs[k]["g"], segs[k]["tf"]
        lag = g[t - n_lag:t]
        X.append(np.r_[lag - lag[-1], lag[-1], tf[t]])
        Y.append(g[t:t + L] - g[t - 1]); last.append(g[t - 1])
    X, Y, last = np.asarray(X), np.asarray(Y), np.asarray(last)
    pred = np.zeros_like(Y)
    k = min(n_folds, len(np.unique(subj_arr)))
    for tr, te in GroupKFold(k).split(X, groups=subj_arr):
        pred[te] = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[tr], Y[tr]).predict(X[te])
    return np.clip(pred + last[:, None], 40, 400)


# ---------------------------------------------------------------- models
def load_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    ctx = int(ck.get("ctx", 96))
    cfg = ck.get("config", {}) if ck.get("model_type") == "v2" else None
    if cfg is not None:
        m = build_v2(cfg).to(device)
    else:
        m = build_from_state_dict(ck["model_state_dict"], ctx, int(ck.get("ar_lags", 0))).to(device)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return dict(model=m, mean=float(ck["mean"]), std=float(ck["std"]), ctx=ctx,
                profile_days=int(cfg.get("profile_days", 0)) if cfg else 0,
                mask_channel=bool(cfg.get("mask_channel", False)) if cfg else False,
                long_days=int(cfg.get("long_days", 0)) if cfg else 0,
                meal_context=bool(cfg.get("meal_context", False)) if cfg else False,
                exc_tokens=bool(cfg.get("exc_tokens", False)) if cfg else False,
                generative=bool(cfg and int(cfg.get("noise_dim", 0)) > 0),
                test=set(ck.get("test_subjects", [])), val=set(ck.get("val_subjects", [])),
                train=set(ck.get("train_subjects", [])), path=path)


def _inputs(M, seg, t):
    """Encoder input and decoder features for origin t, matching train_v2.WindowsV2 (no augmentation)."""
    mean, std, ctx = M["mean"], M["std"], M["ctx"]
    g, tf = seg["g"], seg["tf"]
    cols = [((g[t - ctx:t] - mean) / std)[:, None].astype(np.float32), tf[t - ctx:t]]
    fcols = [tf[t:t + L]]
    if M["profile_days"]:
        key = f"_prof{M['profile_days']}_{mean:.6g}_{std:.6g}"   # cache per normalisation (CV folds differ)
        if key not in seg:
            p, a = personal_profile(seg["g"], M["profile_days"])
            seg[key] = (np.where(np.isfinite(p), (p - mean) / std, 0.0).astype(np.float32), a.astype(np.float32))
        pn, pa = seg[key]
        cols += [pn[t - ctx:t, None], pa[t - ctx:t, None]]
        fcols += [pn[t:t + L, None], pa[t:t + L, None]]
    if M["mask_channel"]:
        cols += [np.isfinite(g[t - ctx:t]).astype(np.float32)[:, None]]
    if M.get("meal_context"):
        mk = f"_meal_{mean:.6g}_{std:.6g}"
        if mk not in seg:
            seg[mk] = meal_context(seg["g"], seg["st"], mean, std)
        cols += [seg[mk][t - ctx:t]]
        fcols += [seg[mk][t:t + L]]
    lf = lag = None
    if M["long_days"]:
        key = f"_hourly_{mean:.6g}_{std:.6g}"
        if key not in seg:
            seg[key] = hourly_patch_stats(seg["g"], seg["st"], mean, std)
        lf, lag = long_context(seg[key], t, M["long_days"])
    return np.concatenate(cols, 1).astype(np.float32), np.concatenate(fcols, 1).astype(np.float32), lf, lag


def context_inputs(M, seg, t):
    """Excursion tokens for origin t (None if the model does not use them)."""
    if not M.get("exc_tokens"):
        return None, None
    ek = f"_exc_{M['mean']:.6g}_{M['std']:.6g}"
    if ek not in seg:
        seg[ek] = excursion_table(seg["g"], seg["st"], M["mean"], M["std"])
    return excursion_tokens(seg[ek], t)


def make_context(M, lfs, lags, exs, eps, device):
    """Context tuple for model calls (`long=`), or None."""
    if not M["long_days"] and not M.get("exc_tokens"):
        return None
    out = ((torch.from_numpy(np.stack(lfs)).to(device), torch.from_numpy(np.stack(lags)).to(device))
           if M["long_days"] else (None, None))
    out += ((torch.from_numpy(np.stack(exs)).to(device), torch.from_numpy(np.stack(eps)).to(device))
            if M.get("exc_tokens") else (None, None))
    return out


@torch.no_grad()
def fc_model(M, segs, origins, device, bs=64, n_samples=32, keep_samples=None, n_keep=16):
    """Point forecasts (mean of n_samples trajectories for generative models).
    keep_samples: boolean array over origins; for those, n_keep raw trajectories are also returned."""
    out, kept = [], []
    mean, std = M["mean"], M["std"]
    torch.manual_seed(0)
    for i in range(0, len(origins), bs):
        xs, fs, lfs, lags = zip(*[_inputs(M, segs[k], t) for k, t in origins[i:i + bs]])
        exs, eps = zip(*[context_inputs(M, segs[k], t) for k, t in origins[i:i + bs]])
        x = torch.from_numpy(np.stack(xs)).to(device); f = torch.from_numpy(np.stack(fs)).to(device)
        lg = make_context(M, lfs, lags, exs, eps, device)
        kw = {"long": lg} if lg is not None else {}
        if M["generative"]:
            S = M["model"].sample(x, f, n_samples, **kw)
            out.append(S.mean(1).cpu().numpy() * std + mean)
            if keep_samples is not None:
                sel = keep_samples[i:i + bs]
                if sel.any():
                    kept.append(S[torch.from_numpy(sel)][:, :n_keep].cpu().numpy() * std + mean)
        else:
            out.append(M["model"](x, f, **kw).cpu().numpy() * std + mean)
    P = np.concatenate(out) if out else np.zeros((0, L))
    if keep_samples is not None and M["generative"]:
        return P, (np.concatenate(kept) if kept else np.zeros((0, n_keep, L)))
    return P, None


# ---------------------------------------------------------------- statistics
def subject_sums(err, subj):
    us, inv = np.unique(subj, return_inverse=True)
    S = np.zeros((len(us), err.shape[1])); np.add.at(S, inv, err)
    return S, np.bincount(inv)


def boot(S, n, rng, B):
    idx = rng.integers(0, len(n), size=(B, len(n)))
    tot = S[idx].sum(1) / n[idx].sum(1)[:, None]
    return np.percentile(tot, 2.5, 0), np.percentile(tot, 97.5, 0), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_path", required=True)
    ap.add_argument("--data_format", default="auto", choices=["auto", "csv", "segment_h5", "pairs"])
    ap.add_argument("--subject_map", default=None)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--model", action="append", default=[], help="NAME=PATH (repeatable)")
    ap.add_argument("--cv_model", action="append", default=[], help="NAME=PATH1,PATH2,... (repeatable)")
    ap.add_argument("--model_ckpt", default=None, help="old interface: same as --model model=PATH")
    ap.add_argument("--eval_subjects_from", default=None)
    ap.add_argument("--eval_split", default="test", choices=["test", "val"])
    ap.add_argument("--origin_step", type=int, default=4)
    ap.add_argument("--max_origins", type=int, default=0, help="random subsample of origins (0 = all)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_samples", type=int, default=32,
                    help="trajectories averaged for the point forecast of generative (v2) models")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.save_path, exist_ok=True)
    rng = np.random.default_rng(0)

    specs = [("model", a.model_ckpt)] if a.model_ckpt else []
    specs += [tuple(s.split("=", 1)) for s in a.model]
    models = {n: [load_ckpt(p, a.device)] for n, p in specs}
    for s in a.cv_model:
        n, ps = s.split("=", 1)
        models[n] = [load_ckpt(p, a.device) for p in ps.split(",")]
    if not models:
        ap.error("give at least one --model / --cv_model / --model_ckpt")
    model_names = list(models)
    max_ctx = max(M["ctx"] for ms in models.values() for M in ms)

    segs = load_segments(a.sample_path, a.data_format, a.subject_map)
    if a.eval_subjects_from:
        ck = torch.load(a.eval_subjects_from, map_location="cpu")
        keep = set(ck[f"{a.eval_split}_subjects"])
        segs = [s for s in segs if s["subject"] in keep]
        print(f"evaluation restricted to {len(keep)} {a.eval_split} subjects of {a.eval_subjects_from}")
    for s in segs:
        s["tf"] = time_of_day_features(s["st"])
    origins = []
    for k, s in enumerate(segs):
        for t in valid_origins(s["g"], max_ctx, L, a.origin_step, need_history=2 * L):
            origins.append((k, int(t)))
    if a.max_origins and len(origins) > a.max_origins:
        origins = [origins[i] for i in sorted(rng.choice(len(origins), a.max_origins, replace=False))]
    subj = np.array([segs[k]["subject"] for k, _ in origins])
    print(f"origins {len(origins)} from {len(np.unique(subj))} subjects (every {a.origin_step * 15} min, "
          f"history >= {max(2 * L, max_ctx) / 4:.0f} h)")

    # leakage guard: single checkpoints must not have trained on evaluation subjects
    for n, ms in models.items():
        if len(ms) == 1 and ms[0]["train"] & set(subj):
            print(f"  WARNING: {n} was trained on {len(ms[0]['train'] & set(subj))} of the evaluation subjects")

    Y = np.stack([segs[k]["g"][t:t + L] for k, t in origins])
    F = {b: np.zeros_like(Y) for b in ["locf", "linear", "seasonal", "profile", "ar"]}
    for i, (k, t) in enumerate(origins):
        g = segs[k]["g"]
        F["locf"][i], F["linear"][i], F["seasonal"][i], F["profile"][i] = fc_naive(g, t)
        F["ar"][i] = fc_ar(g, t)
    F["ridge"] = fc_ridge(segs, origins, subj)
    is_mid = np.array([datetime.fromtimestamp(float(segs[k]["st"][t])).hour == 0 and
                       datetime.fromtimestamp(float(segs[k]["st"][t])).minute < 15 for k, t in origins])
    SAMPLES = {}
    for n, ms in models.items():
        if len(ms) == 1:
            F[n], smp = fc_model(ms[0], segs, origins, a.device, n_samples=a.n_samples, keep_samples=is_mid)
            if smp is not None:
                SAMPLES[n] = smp
        else:
            F[n] = np.full_like(Y, np.nan)
            smp_all = None
            for M in ms:
                sel = np.where(np.isin(subj, list(M["test"])))[0]
                if len(sel):
                    P, smp = fc_model(M, segs, [origins[i] for i in sel], a.device, n_samples=a.n_samples,
                                      keep_samples=is_mid[sel])
                    F[n][sel] = P
                    if smp is not None:
                        if smp_all is None:
                            smp_all = np.full((int(is_mid.sum()),) + smp.shape[1:], np.nan)
                        mid_pos = np.cumsum(is_mid) - 1
                        smp_all[mid_pos[sel[is_mid[sel]]]] = smp
            if np.isnan(F[n]).any():
                raise RuntimeError(f"{n}: some evaluation subjects are in no fold's test set")
            if smp_all is not None:
                SAMPLES[n] = smp_all
    if SAMPLES:
        np.savez_compressed(os.path.join(a.save_path, "forecast_samples_midnight.npz"),
                            origin_index=np.where(is_mid)[0], **SAMPLES)
        print(f"saved {list(SAMPLES)} sample trajectories for {int(is_mid.sum())} midnight origins")
    methods = model_names + BASELINES

    hour = np.array([datetime.fromtimestamp(float(segs[k]["st"][t])).hour
                     for k, t in origins])
    roc = np.array([(segs[k]["g"][t - 1] - segs[k]["g"][t - 3]) / 30.0 for k, t in origins])
    pd.DataFrame({"subject": subj, "segment": [segs[k]["name"] for k, _ in origins],
                  "origin_index": [t for _, t in origins],
                  "origin_time": [datetime.fromtimestamp(float(segs[k]["st"][t])).strftime("%Y-%m-%d %H:%M")
                                  for k, t in origins],
                  "origin_hour": hour, "rate_mgdl_per_min": roc,
                  "last_glucose": [segs[k]["g"][t - 1] for k, t in origins]}
                 ).to_csv(os.path.join(a.save_path, "origins.csv"), index=False)
    np.savez_compressed(os.path.join(a.save_path, "forecasts.npz"), y=Y, **F)

    AE = {m: np.abs(F[m] - Y) for m in methods}
    rows = []
    for m in methods:
        S, n = subject_sums(AE[m], subj)
        lo, hi, _ = boot(S, n, rng, a.n_boot)
        rmse = np.sqrt(((F[m] - Y) ** 2).mean(0))
        for h in range(L):
            rows.append(dict(method=m, horizon_min=(h + 1) * 15, mae=AE[m][:, h].mean(), mae_lo=lo[h], mae_hi=hi[h],
                             rmse=rmse[h]))
    curve = pd.DataFrame(rows)
    curve.to_csv(os.path.join(a.save_path, "horizon_curve.csv"), index=False)
    mae_tab = curve.pivot(index="horizon_min", columns="method", values="mae")
    best = mae_tab[BASELINES].idxmin(axis=1).values

    cmp_rows, summary = [], []
    for m in model_names:
        D = np.stack([AE[m][:, h] - AE[best[h]][:, h] for h in range(L)], 1)
        S, n = subject_sums(D, subj)
        lo, hi, tot = boot(S, n, rng, a.n_boot)
        p = 2 * np.minimum((tot <= 0).mean(0), (tot >= 0).mean(0))
        Sm, _ = subject_sums(AE[m], subj)
        Sb = np.stack([subject_sums(AE[best[h]][:, [h]], subj)[0][:, 0] for h in range(L)], 1)
        win = (Sm < Sb).mean(0)
        c = pd.DataFrame(dict(model=m, horizon_min=np.arange(1, L + 1) * 15, best_baseline=best,
                              mae_model=mae_tab[m].values,
                              mae_best=[mae_tab.loc[i, b] for i, b in zip(mae_tab.index, best)],
                              delta=D.mean(0), ci_lo=lo, ci_hi=hi, p_boot=p, subject_win_rate=win))
        c["skill"] = 1 - c.mae_model / c.mae_best
        cmp_rows.append(c)
        sig = (c.ci_hi < 0).values
        contiguous = 0
        for ok, hm in zip(sig, c.horizon_min):
            if ok: contiguous = int(hm)
            elif contiguous: break
        summary.append(dict(model=m, sig_better_horizons_min=",".join(str(x) for x in c.horizon_min[sig]),
                            longest_sig_better_min=int(c.horizon_min[sig].max()) if sig.any() else 0,
                            first_contiguous_block_end_min=contiguous))
    cmp_ = pd.concat(cmp_rows)
    cmp_.to_csv(os.path.join(a.save_path, "model_vs_best_baseline.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(a.save_path, "crossover_summary.csv"), index=False)

    prs = []
    for m in model_names:
        for b in BASELINES + [x for x in model_names if x != m]:
            Sd, nd = subject_sums(AE[m] - AE[b], subj)
            l2, h2, t2 = boot(Sd, nd, rng, a.n_boot)
            p2 = 2 * np.minimum((t2 <= 0).mean(0), (t2 >= 0).mean(0))
            for h in REPORT_H:
                prs.append(dict(model=m, reference=b, horizon_min=h * 15, mae_model=AE[m][:, h - 1].mean(),
                                mae_reference=AE[b][:, h - 1].mean(), delta=(AE[m] - AE[b])[:, h - 1].mean(),
                                ci_lo=l2[h - 1], ci_hi=h2[h - 1], p_boot=p2[h - 1]))
    pd.DataFrame(prs).to_csv(os.path.join(a.save_path, "pairwise_comparison.csv"), index=False)

    groups = {"night (0-6h)": hour < 6, "day (6-24h)": hour >= 6,
              "stable |ROC|<1": np.abs(roc) < 1, "changing |ROC|>=1": np.abs(roc) >= 1,
              "midnight origins": hour == 0}
    sub = [dict(group=g, n=int(mk.sum()), method=m, horizon_min=h * 15, mae=AE[m][mk, h - 1].mean())
           for g, mk in groups.items() if mk.any() for m in methods for h in REPORT_H]
    sub = pd.DataFrame(sub)
    sub.to_csv(os.path.join(a.save_path, "subgroup_mae.csv"), index=False)

    # figure
    palette = ["#c0392b", "#e67e22", "#16a085", "#2c3e50", "#7f8c8d", "#2980b9", "#27ae60", "#8e44ad", "#d68910",
               "#c71585", "#1abc9c"]
    col = {m: palette[i % len(palette)] for i, m in enumerate(model_names)}
    col.update({"locf": "#34495e", "linear": "#95a5a6", "seasonal": "#2980b9", "profile": "#27ae60",
                "ar": "#8e44ad", "ridge": "#b9770e"})
    hm = np.arange(1, L + 1) * 15
    ticks, labels = [15, 30, 60, 120, 240, 480, 1440], ["15m", "30m", "1h", "2h", "4h", "8h", "24h"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in methods:
        c = curve[curve.method == m]
        ls = "-" if m in model_names else "--"
        ax[0].plot(hm, c.mae, ls, label=m, color=col[m], lw=2.2 if m in model_names else 1.2)
        ax[0].fill_between(hm, c.mae_lo, c.mae_hi, color=col[m], alpha=0.10)
    ymax = float(np.nanpercentile(curve[curve.method != "linear"].mae_hi, 99)) * 1.1
    ax[0].set_ylim(0, ymax)
    ax[1].axhline(0, color="k", lw=0.8)
    for m in model_names:
        c = cmp_[cmp_.model == m]
        ax[1].plot(hm, c.delta, color=col[m], label=m)
        ax[1].fill_between(hm, c.ci_lo, c.ci_hi, color=col[m], alpha=0.18)
    for x_ in ax:
        x_.set_xscale("log"); x_.set_xticks(ticks); x_.set_xticklabels(labels); x_.set_xlabel("forecast horizon")
        x_.legend(fontsize=8)
    ax[0].set_ylabel("MAE (mg/dL)"); ax[0].set_title("MAE by horizon")
    ax[1].set_ylabel("MAE model − best baseline (mg/dL)"); ax[1].set_title("below 0 = model better than best baseline")
    plt.tight_layout(); plt.savefig(os.path.join(a.save_path, "fig_horizon_curve.pdf")); plt.close()

    pd.set_option("display.width", 220)
    print("\n== MAE (mg/dL) at selected horizons ==")
    print(mae_tab.loc[[h * 15 for h in REPORT_H], methods].round(2).to_string())
    print("\n== best baseline per horizon ==")
    print(dict(zip([h * 15 for h in REPORT_H], [best[h - 1] for h in REPORT_H])))
    print("\n== models vs best baseline ==")
    print(cmp_[cmp_.horizon_min.isin([h * 15 for h in REPORT_H])]
          [["model", "horizon_min", "best_baseline", "mae_model", "mae_best", "delta", "ci_lo", "ci_hi",
            "subject_win_rate"]].round(3).to_string(index=False))
    print("\n== crossover ==")
    print(pd.DataFrame(summary)[["model", "longest_sig_better_min", "first_contiguous_block_end_min"]].to_string(index=False))
    print("\nSaved to", os.path.abspath(a.save_path))


if __name__ == "__main__":
    main()
