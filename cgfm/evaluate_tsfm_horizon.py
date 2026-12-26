#
# Zero-shot general time-series foundation models (TSFMs) on the SAME rolling origins as an existing
# evaluate_horizon_curve.py output directory, so they can be added to the horizon map.
#
#   chronos2_<C>   amazon/chronos-2                 median of the quantile head
#   timesfm25_<C>  google/timesfm-2.5-200m-pytorch  point forecast (median), NaNs linearly interpolated
#   <C> = context length in 15-min points (all observed history up to C points before the origin;
#         672 = 7 days, i.e. the same amount of history PHAGE-FM sees through its 7-day profile / long context)
#
# Runs in its own environment (requirements_tsfm.txt); if torch native ops cannot be built, set
# TORCH_DISABLE_NATIVE_JIT=1 (torch's triton-native ops cannot be built here).
#
#   TORCH_DISABLE_NATIVE_JIT=1 TZ=Asia/Tokyo python evaluate_tsfm_horizon.py --eval_dir ./eval_v2_CGMacros \
#       --sample_path ../7_Dataset_Prediction_CGMacros/dataset_v2 --ref mJEPA Final Full
#
# Outputs in <eval_dir>/tsfm/: forecasts_tsfm.npz, horizon_curve_tsfm.csv (all methods),
# pairwise_vs_tsfm.csv (ref model - TSFM, subject-level paired bootstrap), fig_horizon_tsfm.pdf
#
import os
import argparse

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cgm_series import L, load_segments
from evaluate_horizon_curve import subject_sums, boot, BASELINES, REPORT_H


def contexts(segs, by_name, org, C):
    out = []
    for name, t in org:
        g = segs[by_name[name]]["g"]
        x = np.asarray(g[max(0, t - C):t], dtype=np.float32)
        out.append(x[np.argmax(np.isfinite(x)):])          # strip leading NaNs
    return out


def run_chronos2(ctx, bs, device):
    from chronos import BaseChronosPipeline
    p = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device)
    P = []
    for i in range(0, len(ctx), bs):
        _, mean = p.predict_quantiles([torch.from_numpy(x)[None] for x in ctx[i:i + bs]], prediction_length=L,
                                      quantile_levels=[0.5], batch_size=bs)
        P.append(np.stack([m[0].float().cpu().numpy() for m in mean]))
        print(f"    chronos2 {i + bs}/{len(ctx)}", end="\r", flush=True)
    return np.concatenate(P)


def run_timesfm25(ctx, C, bs):
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=max(C, 32), max_horizon=L, normalize_inputs=True,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=True, fix_quantile_crossing=True, per_core_batch_size=bs))
    P = []
    for i in range(0, len(ctx), bs * 8):
        pt, _ = m.forecast(horizon=L, inputs=[x.astype(np.float64) for x in ctx[i:i + bs * 8]])
        P.append(pt[:len(ctx[i:i + bs * 8])])
        print(f"    timesfm25 {i + bs * 8}/{len(ctx)}", end="\r", flush=True)
    return np.concatenate(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--sample_path", required=True)
    ap.add_argument("--data_format", default="auto")
    ap.add_argument("--subject_map", default=None)
    ap.add_argument("--contexts", type=int, nargs="+", default=[96, 672])
    ap.add_argument("--tsfm", nargs="+", default=["chronos2", "timesfm25"])
    ap.add_argument("--ref", nargs="+", default=["mJEPA", "Final", "Full"])
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = os.path.join(a.eval_dir, "tsfm"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)

    o = pd.read_csv(os.path.join(a.eval_dir, "origins.csv"))
    Z = dict(np.load(os.path.join(a.eval_dir, "forecasts.npz")))
    Y = Z.pop("y")
    segs = load_segments(a.sample_path, a.data_format, a.subject_map)
    by_name = {s["name"]: k for k, s in enumerate(segs)}
    if len(by_name) != len(segs):
        raise RuntimeError("segment names are not unique")
    org = list(zip(o.segment, o.origin_index.astype(int)))
    Yr = np.stack([segs[by_name[n]]["g"][t:t + L] for n, t in org])
    if not np.allclose(Yr, Y, equal_nan=True):
        raise RuntimeError("origins.csv does not reproduce forecasts.npz targets")
    subj = o.subject.values
    print(f"{len(org)} origins, {len(np.unique(subj))} subjects")

    cache = os.path.join(out, "forecasts_tsfm.npz")
    T = dict(np.load(cache)) if os.path.exists(cache) else {}
    for C in a.contexts:
        ctx = None
        for name in a.tsfm:
            key = f"{name}_{C}"
            if key in T:
                continue
            ctx = ctx if ctx is not None else contexts(segs, by_name, org, C)
            print(f"  {key} ...", flush=True)
            P = run_chronos2(ctx, a.batch_size, a.device) if name == "chronos2" else run_timesfm25(ctx, C, 64)
            T[key] = np.clip(P, 40, 400).astype(np.float32)
            np.savez_compressed(cache, **T)
            print(f"  {key}: MAE@30m {np.abs(T[key][:, 1] - Y[:, 1]).mean():.2f}  "
                  f"@2h {np.abs(T[key][:, 7] - Y[:, 7]).mean():.2f}  @24h {np.abs(T[key][:, 95] - Y[:, 95]).mean():.2f}")
    tsfm = [k for k in T if any(k.startswith(n + "_") for n in a.tsfm) and int(k.rsplit("_", 1)[1]) in a.contexts]
    ref = [r for r in a.ref if r in Z]
    seeds = {r: [k for k in (r, r + "_s2", r + "_s3") if k in Z] for r in ref}

    F = {**{m: Z[m] for m in BASELINES + ref}, **{k: T[k] for k in tsfm}}
    for r, ks in seeds.items():
        if len(ks) > 1:
            F[r + "_3seed"] = np.mean([Z[k] for k in ks], 0)      # seed-ensemble point forecast (reported apart)
    rows = []
    for m, P in F.items():
        AE = np.abs(P - Y)
        S, n = subject_sums(AE, subj)
        lo, hi, _ = boot(S, n, rng, a.n_boot)
        for h in range(L):
            rows.append(dict(method=m, horizon_min=(h + 1) * 15, mae=AE[:, h].mean(), mae_lo=lo[h], mae_hi=hi[h],
                             rmse=np.sqrt(((P[:, h] - Y[:, h]) ** 2).mean())))
    curve = pd.DataFrame(rows)
    curve.to_csv(os.path.join(out, "horizon_curve_tsfm.csv"), index=False)

    prs = []
    for r in ref:
        for b in tsfm:
            D = np.abs(Z[r] - Y) - np.abs(T[b] - Y)
            Sd, nd = subject_sums(D, subj)
            lo, hi, tot = boot(Sd, nd, rng, a.n_boot)
            p = 2 * np.minimum((tot <= 0).mean(0), (tot >= 0).mean(0))
            Sm, _ = subject_sums(np.abs(Z[r] - Y), subj); Sb, _ = subject_sums(np.abs(T[b] - Y), subj)
            win = (Sm < Sb).mean(0)
            for h in range(L):
                prs.append(dict(model=r, tsfm=b, horizon_min=(h + 1) * 15, mae_model=np.abs(Z[r] - Y)[:, h].mean(),
                                mae_tsfm=np.abs(T[b] - Y)[:, h].mean(), delta=D[:, h].mean(), ci_lo=lo[h],
                                ci_hi=hi[h], p_boot=p[h], subject_win_rate=win[h]))
    prs = pd.DataFrame(prs)
    prs.to_csv(os.path.join(out, "pairwise_vs_tsfm.csv"), index=False)

    tab = curve.pivot(index="horizon_min", columns="method", values="mae")
    show = ref + [r + "_3seed" for r in ref if r + "_3seed" in tab] + tsfm + BASELINES
    pd.set_option("display.width", 250)
    print("\n== MAE (mg/dL) ==")
    print(tab.loc[[h * 15 for h in REPORT_H], show].round(2).to_string())
    print("\n== ref model - TSFM (negative = PHAGE-FM better); * = 95% CI excludes 0 ==")
    s = prs[prs.horizon_min.isin([h * 15 for h in REPORT_H])].copy()
    s["cell"] = s.delta.round(2).astype(str) + np.where(s.ci_hi < 0, "*", np.where(s.ci_lo > 0, "+", ""))
    print(s.pivot(index=["model", "tsfm"], columns="horizon_min", values="cell").to_string())

    hm = np.arange(1, L + 1) * 15
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in show:
        c = curve[curve.method == m]
        is_t, is_r = m in tsfm, m in ref or m.endswith("_3seed")
        if not (is_t or is_r or m in ("locf", "profile", "ar", "ridge")):
            continue
        ax[0].plot(hm, c.mae, ":" if is_t else ("-" if is_r else "--"), lw=2 if (is_t or is_r) else 1, label=m)
    for b in tsfm:
        c = prs[(prs.model == ref[0]) & (prs.tsfm == b)]
        l, = ax[1].plot(hm, c.delta, label=f"{ref[0]} − {b}")
        ax[1].fill_between(hm, c.ci_lo, c.ci_hi, color=l.get_color(), alpha=0.18)
    ax[1].axhline(0, color="k", lw=0.8)
    for x_ in ax:
        x_.set_xscale("log"); x_.set_xticks([15, 30, 60, 120, 240, 480, 1440])
        x_.set_xticklabels(["15m", "30m", "1h", "2h", "4h", "8h", "24h"]); x_.set_xlabel("forecast horizon")
        x_.legend(fontsize=7)
    ax[0].set_ylabel("MAE (mg/dL)"); ax[1].set_ylabel("MAE difference (mg/dL), <0 = PHAGE-FM better")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_horizon_tsfm.pdf")); plt.close()
    print("\nSaved to", os.path.abspath(out))


if __name__ == "__main__":
    main()
