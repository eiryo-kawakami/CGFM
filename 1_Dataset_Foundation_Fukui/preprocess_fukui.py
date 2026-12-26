#
# Japan-Fukui (finalised extract, 2025-04-01..2026-03-31, one record per patient) -> dataset_6_Add format.
# Same rules as ../1_Dataset_Foundation_PHAGE/1_..6_Preprocess_*.py, vectorised:
#   1-2  one file per person, sorted by time stamp (ID = "P" + patient_id, so the split is by person)
#   3-4  a gap > 60 min starts a new segment  (<ID>.csv if no gap, else <ID>_<k>.csv)
#   5    segments with < 192 readings are dropped; gaps of 20-30 / 30-45 / 45-60 min get 1 / 2 / 3 empty rows
#   6    empty glucose and time stamps are filled by linear interpolation (TIME stays empty)
#
#   TZ=Asia/Tokyo python preprocess_fukui.py <raw csv> <out dir>
#
import os
import sys

import numpy as np
import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
r = pd.read_csv(RAW, dtype={"patient_id": str}, usecols=["patient_id", "recorded_at", "glucose"])
print("rows", len(r), "patients", r.patient_id.nunique())
t = r.recorded_at.str.split(".").str[0].str.replace("T", " ").str[:19]          # local (JST) clock time
r["TIME"] = t
r["STAMP"] = ((pd.to_datetime(r.recorded_at, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).astype("int64")  # true epoch seconds
r = r.sort_values(["patient_id", "STAMP"], kind="stable")
n_seg = n_pts = n_drop = 0
for pid, d in r.groupby("patient_id", sort=True):
    sid = "P" + pid
    st = d.STAMP.to_numpy(np.int64); g = d.glucose.to_numpy(float); tm = d.TIME.to_numpy(object)
    gap = np.diff(st)
    cuts = np.where(gap > 3600)[0] + 1
    bounds = np.r_[0, cuts, len(st)]
    multi = len(cuts) > 0
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        if b - a < 192:
            n_drop += 1
            continue
        s, gg, tt = st[a:b], g[a:b], tm[a:b]
        dg = np.diff(s)
        nb = np.zeros(len(s), int)
        nb[1:] = np.select([dg <= 1200, dg <= 1800, dg <= 2700, dg <= 3600], [0, 1, 2, 3], 0)
        pos = np.arange(len(s)) + np.cumsum(nb)
        n = pos[-1] + 1
        G = np.full(n, np.nan); S = np.full(n, np.nan); T = np.full(n, "", dtype=object)
        G[pos] = gg; S[pos] = s; T[pos] = tt
        G[G < 0] = np.nan
        G = pd.Series(G).interpolate(method="linear").to_numpy()
        S = pd.Series(S).interpolate(method="linear").to_numpy()
        name = f"{sid}_{k}" if multi else sid
        pd.DataFrame({"ID": sid, "GLU": G, "TIME": T, "TIME STAMP": S}).to_csv(os.path.join(OUT, name + ".csv"), index=False)
        n_seg += 1; n_pts += n
print(f"segments {n_seg}, points {n_pts:,} ({n_pts/96:,.0f} days), short segments dropped {n_drop}")
