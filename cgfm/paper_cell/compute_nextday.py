#
# Per-day next-day metrics (forecast issued at 00:00 for the next 24 h) for the scatter panels of
# fig_nextday. Same day selection and metric definitions as evaluate_nextday_metrics.py.
#   observed day, previous day ("seasonal"), 7-day... profile, Base (point forecast, 3 seeds averaged),
#   CGFM = mJEPA, metrics of each of 16 sampled trajectories averaged ("_gen"), then over 3 seeds.
#
#   python paper_cell/compute_nextday.py   ->  paper_cell/tables/nd_perday_<test>.csv
#
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from evaluate_nextday_metrics import day_metrics  # noqa: E402

TESTS = {"PHAGEtest": "./eval_v2_PHAGEtest", "CGMacros": "./eval_v2_CGMacros"}
Q = ["mean", "sd", "cv", "tir"]

for test, d in TESTS.items():
    o = pd.read_csv(os.path.join(d, "origins.csv"))
    minute = pd.to_datetime(o.origin_time).dt.minute.values
    sel = ((o.origin_hour == 0).values & (minute < 15))
    idx = np.where(sel)[0]
    F = np.load(os.path.join(d, "forecasts.npz"))
    Z = np.load(os.path.join(d, "forecast_samples_midnight.npz"))
    assert np.array_equal(Z["origin_index"], idx)
    out = pd.DataFrame({"subject": o.subject.values[idx], "origin_time": o.origin_time.values[idx]})
    M = {"obs": day_metrics(F["y"][idx]), "prevday": day_metrics(F["seasonal"][idx]),
         "profile": day_metrics(F["profile"][idx])}
    M["base"] = {q: np.mean([day_metrics(F[m][idx])[q] for m in ("Base", "Base_s2", "Base_s3")], 0) for q in Q}
    gen = []
    for m in ("mJEPA", "mJEPA_s2", "mJEPA_s3"):
        S = Z[m]
        per = [day_metrics(S[:, j]) for j in range(S.shape[1])]
        gen.append({q: np.nanmean(np.stack([p[q] for p in per]), 0) for q in Q})
    M["phage"] = {q: np.mean([g[q] for g in gen], 0) for q in Q}
    M["phage_s1"] = gen[0]
    for k, v in M.items():
        for q in Q:
            out[f"{k}_{q}"] = v[q]
    out.to_csv(f"./paper_cell/tables/nd_perday_{test}.csv", index=False)
    print(test, len(out), "days", out.subject.nunique(), "subjects")
