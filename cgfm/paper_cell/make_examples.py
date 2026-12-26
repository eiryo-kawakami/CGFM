#
# Example forecasts for the paper figures (CGMacros only; public data). Cases are chosen by a fixed rule so that
# they are typical, not the best ones:
#   Figure 2 (rolling origins): participants are split into tertiles of mean glucose. Candidate origins are
#     06:00-12:59 with a rise or fall of >= 40 mg/dL within the next 4 h (meal-related change). In each tertile the
#     origin whose CGFM all-horizon MAE is closest to the tertile median is shown (one origin per participant).
#     A 4th case shows the typical failure mode: in the lowest tertile, the origin at the 90th percentile of the
#     mean 12-24 h bias (overprediction in normoglycaemia; another participant).
#   Figure 4 (midnight origins): in each tertile, the day whose next-day SD error (CGFM, mean over samples) is
#     closest to the tertile median (one day per participant).
# CGFM bands: 3 seeds x 32 sampled trajectories (hourly-correlated noise), 10-90% quantiles; line: 3-seed point
# forecast (as evaluated). Run after paper_cell/install_corrnoise.py.
#
#   python paper_cell/make_examples.py      -> paper_cell/tables/examples_cgmacros.npz, examples_cgmacros.csv
#
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.chdir(os.path.dirname(HERE))
from cgm_series import load_segments, time_of_day_features  # noqa: E402
from evaluate_horizon_curve import load_ckpt, fc_model  # noqa: E402

D = "./eval_v2_CGMacros"
CGM = "../7_Dataset_Prediction_CGMacros/dataset_v2"
SEEDS = ["./exp/v2_mJEPA/best_model.pth", "./exp/v2_mJEPA_s2/best_model.pth", "./exp/v2_mJEPA_s3/best_model.pth"]
TER = ["lower", "middle", "upper"]


def main():
    o = pd.read_csv(os.path.join(D, "origins.csv"))
    Z = np.load(os.path.join(D, "forecasts.npz"))
    T = np.load(os.path.join(D, "tsfm", "forecasts_tsfm.npz"))
    Y = Z["y"]
    P = np.mean([Z[k] for k in ("mJEPA", "mJEPA_s2", "mJEPA_s3")], 0)
    AR, CH = Z["ar"], T["chronos2_672"]
    E = np.load("./paper_ensemble/forecasts_ensemble.npz")["CGMacros/primary"]
    m = o.groupby("subject").last_glucose.mean()
    ter = pd.qcut(m.rank(method="first"), 3, labels=TER)
    o["tertile"] = o.subject.map(ter).astype(str)
    mae = np.abs(P - Y).mean(1)
    rng4 = np.ptp(Y[:, :16], 1)

    rows = []
    used = set()
    cand = (o.origin_hour.between(6, 12)) & (rng4 >= 40)
    for t in TER:
        idx = np.where(cand & (o.tertile == t))[0]
        med = np.median(mae[idx])
        for i in idx[np.argsort(np.abs(mae[idx] - med))]:
            if o.subject[i] not in used:
                used.add(o.subject[i]); rows.append(dict(i=i, kind="rolling", case=f"{t} tertile")); break
    idx = np.where(o.tertile == "lower")[0]
    bias = (P[idx, 48:] - Y[idx, 48:]).mean(1)
    q = np.quantile(bias, 0.9)
    for i in idx[np.argsort(np.abs(bias - q))]:
        if o.subject[i] not in used:
            used.add(o.subject[i]); rows.append(dict(i=i, kind="rolling", case="failure: overprediction")); break

    # next day (midnight origins, samples saved by evaluate_horizon_curve.py, seed 1, 16 trajectories)
    S = np.load(os.path.join(D, "forecast_samples_midnight.npz"))
    minute = pd.to_datetime(o.origin_time).dt.minute.values
    mid = np.where((o.origin_hour == 0).values & (minute < 15))[0]
    smp = S["mJEPA"]
    sd_err = np.abs(smp.std(2, ddof=1).mean(1) - Y[mid].std(1, ddof=1))
    used_n = set()
    for t in TER:
        sel = np.where(o.tertile.values[mid] == t)[0]
        med = np.median(sd_err[sel])
        for p in sel[np.argsort(np.abs(sd_err[sel] - med))]:
            if o.subject[mid[p]] not in used_n:
                used_n.add(o.subject[mid[p]]); rows.append(dict(i=mid[p], kind="nextday", case=f"{t} tertile", p=p))
                break
    sel = pd.DataFrame(rows)

    # history and fresh samples for the rolling cases
    segs = load_segments(CGM)
    for s in segs:
        s["tf"] = time_of_day_features(s["st"])
    by = {s["name"]: k for k, s in enumerate(segs)}
    orig = [(by[o.segment[i]], int(o.origin_index[i])) for i in sel.i]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    samples = []
    for ck in SEEDS:
        M = load_ckpt(ck, dev)
        M["model"].noise_local_knots = 25          # hourly-correlated generation noise (CGFM default)
        _, sm = fc_model(M, segs, orig, dev, n_samples=32, keep_samples=np.ones(len(orig), bool), n_keep=32)
        samples.append(sm)
    samples = np.concatenate(samples, 1)                       # [cases, 96, 96]
    hist = np.stack([segs[k]["g"][t - 96:t] for k, t in orig])  # previous 24 h
    out = dict(y=Y[sel.i], cgfm=P[sel.i], ar=AR[sel.i], chronos=CH[sel.i], ens=E[sel.i], hist=hist,
               samples=samples.astype(np.float32),
               nd_samples=np.stack([smp[int(p)] if k == "nextday" else np.full((16, 96), np.nan)
                                    for k, p in zip(sel.kind, sel.get("p", pd.Series([np.nan] * len(sel))))]))
    np.savez_compressed("./paper_cell/tables/examples_cgmacros.npz", **out)
    sel["subject"] = o.subject.values[sel.i]; sel["origin_time"] = o.origin_time.values[sel.i]
    sel["mean_glucose_subject"] = sel.subject.map(m).round(1)
    sel["cgfm_mae_all_h"] = mae[sel.i].round(2)
    sel["ar_mae_0_1h"] = np.abs(AR[sel.i, :4] - Y[sel.i, :4]).mean(1).round(2)
    sel["cgfm_mae_0_1h"] = np.abs(P[sel.i, :4] - Y[sel.i, :4]).mean(1).round(2)
    sel.to_csv("./paper_cell/tables/examples_cgmacros.csv", index=False)
    print(sel.to_string())


if __name__ == "__main__":
    main()
