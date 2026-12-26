#
# License-free long-horizon partner for the PHAGE-FM ensemble: a direct 96-output Ridge regression trained ONLY
# on the PHAGE training subjects of the mJEPA split (same train/val/test split as every PHAGE-FM run).
# Regularisation strength is chosen on the PHAGE validation subjects (eval_v2_PHAGEval origins).
#
# Features at origin t (mg/dL; m7 = mean of the observed glucose over the previous 7 days):
#   last 6 h (24 points) - last value, last - m7, m24h - m7, m48h - m7, m7, SD over 7 days,
#   yesterday at the 96 target clock times - m7          ("seasonal")
#   7-day profile at the 96 target clock times - m7     (nanmean of the same clock time on the previous 7 days;
#                                                        missing -> 0) and its availability fraction
#   time of day of the origin (2 harmonics)
# Target: y[t:t+96] - m7.
#
#   TZ=Asia/Tokyo python train_ridge_long.py
#
# Output: <eval_dir>/tsfm/forecasts_simple.npz with key "ridgeP" for each eval dir, ./exp/ridge_long.npz
#
import os

import numpy as np
import pandas as pd
import torch

from cgm_series import L, load_segments, valid_origins, time_of_day_features

PHAGE = "../1_Dataset_Foundation_Fukui/dataset_6_Add"
CGM = "../7_Dataset_Prediction_CGMacros/dataset_v2"
EVAL = {"./eval_v2_PHAGEval": PHAGE, "./eval_v2_PHAGEtest": PHAGE, "./eval_v2_CGMacros": CGM}
ALPHAS = np.logspace(0, 5, 11)
N_TRAIN = 300_000


def features(g, tf, t):
    x7 = g[max(0, t - 7 * L):t]
    m7 = np.nanmean(x7)
    lag = g[t - 24:t]
    last = lag[-1]
    seas = g[t - L:t] - m7
    idx = t + np.arange(L)[:, None] - L * np.arange(1, 8)[None]           # [96, 7] same clock, previous 7 days
    v = np.where(idx >= 0, g[np.clip(idx, 0, None)], np.nan)
    n = np.isfinite(v).sum(1)
    prof = np.where(n > 0, np.nansum(v, 1) / np.maximum(n, 1) - m7, 0.0)
    avail = n / 7
    s, c = tf[t]
    f = np.r_[lag - last, last - m7, np.nanmean(g[t - L:t]) - m7, np.nanmean(g[t - 2 * L:t]) - m7, m7,
              np.nanstd(x7), seas, prof, avail.mean(), s, c, 2 * s * c, c * c - s * s]
    return np.nan_to_num(f), m7


def build(segs, origins):
    X, B = zip(*[features(segs[k]["g"], segs[k]["tf"], t) for k, t in origins])
    return np.asarray(X), np.asarray(B)


def main():
    rng = np.random.default_rng(0)
    ck = torch.load("./exp/v2_mJEPA/best_model.pth", map_location="cpu", weights_only=False)
    train_s = set(ck["train_subjects"])
    seg_cache = {}

    def segs_of(path):
        if path not in seg_cache:
            S = load_segments(path)
            for s in S:
                s["tf"] = time_of_day_features(s["st"])
            seg_cache[path] = S
        return seg_cache[path]

    S = segs_of(PHAGE)
    org = [(k, int(t)) for k, s in enumerate(S) if s["subject"] in train_s
           for t in valid_origins(s["g"], 2 * L, L, 4, need_history=2 * L)]
    print(f"training origins available: {len(org)} from {len(train_s)} train subjects")
    org = [org[i] for i in sorted(rng.choice(len(org), min(N_TRAIN, len(org)), replace=False))]
    X, B = build(S, org)
    Y = np.stack([S[k]["g"][t:t + L] for k, t in org]) - B[:, None]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    ym = Y.mean(0)

    # alpha on PHAGE validation origins (closed-form ridge for each alpha)
    o = pd.read_csv("./eval_v2_PHAGEval/origins.csv")
    by = {s["name"]: k for k, s in enumerate(S)}
    vorg = [(by[n], int(t)) for n, t in zip(o.segment, o.origin_index)]
    Xv, Bv = build(S, vorg)
    Yv = np.load("./eval_v2_PHAGEval/forecasts.npz")["y"]
    G = Xs.T @ Xs; R = Xs.T @ (Y - ym)
    best = None
    for a in ALPHAS:
        Wt = np.linalg.solve(G + a * np.eye(len(G)), R)
        P = np.clip(((Xv - mu) / sd) @ Wt + ym + Bv[:, None], 40, 400)
        mae = np.abs(P - Yv).mean()
        print(f"  alpha {a:9.1f}: val MAE {mae:.3f}  (15m {np.abs(P - Yv)[:, 0].mean():.2f}, "
              f"2h {np.abs(P - Yv)[:, 7].mean():.2f}, 24h {np.abs(P - Yv)[:, 95].mean():.2f})")
        if best is None or mae < best[0]:
            best = (mae, a, Wt)
    _, a, Wt = best
    print(f"chosen alpha {a}")
    os.makedirs("./exp", exist_ok=True)
    np.savez("./exp/ridge_long.npz", W=Wt, mu=mu, sd=sd, ym=ym, alpha=a)

    for d, path in EVAL.items():
        Sd = segs_of(path)
        byd = {s["name"]: k for k, s in enumerate(Sd)}
        o = pd.read_csv(os.path.join(d, "origins.csv"))
        Xd, Bd = build(Sd, [(byd[n], int(t)) for n, t in zip(o.segment, o.origin_index)])
        P = np.clip(((Xd - mu) / sd) @ Wt + ym + Bd[:, None], 40, 400).astype(np.float32)
        Yd = np.load(os.path.join(d, "forecasts.npz"))["y"]
        out = os.path.join(d, "tsfm", "forecasts_simple.npz")
        Z = dict(np.load(out)) if os.path.exists(out) else {}
        Z["ridgeP"] = P
        np.savez_compressed(out, **Z)
        print(f"{d}: ridgeP MAE 15m {np.abs(P - Yd)[:, 0].mean():.2f}  2h {np.abs(P - Yd)[:, 7].mean():.2f}  "
              f"8h {np.abs(P - Yd)[:, 31].mean():.2f}  24h {np.abs(P - Yd)[:, 95].mean():.2f}  all {np.abs(P - Yd).mean():.2f}")


if __name__ == "__main__":
    main()
