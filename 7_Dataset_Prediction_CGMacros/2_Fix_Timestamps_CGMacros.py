# -*- coding: utf-8 -*-
"""
Convert the existing CGMacros H5 files (dataset/) to the corrected
time-stamp convention (dataset_v2/) without re-reading the raw CSVs.

Old preprocessing: naive clock time -> astype("int64")//1e9  (= treated as UTC)
Fixed preprocessing: naive clock time -> datetime.timestamp() (local tz)

Therefore new_stamp = datetime.utcfromtimestamp(old_stamp) interpreted in local
time -> .timestamp().  Under JST this equals old_stamp - 32400.
Glucose values are copied unchanged. Result is identical to rerunning
1_Preprocess_Prediction_CGMacros.py (fixed version) on the raw CSVs.

Usage: TZ=Asia/Tokyo python 2_Fix_Timestamps_CGMacros.py --src ./dataset --dst ./dataset_v2
"""
import argparse, datetime, glob, os
import h5py, numpy as np

def fix(stamps):
    return np.asarray([int(datetime.datetime.fromtimestamp(int(s), datetime.timezone.utc).replace(tzinfo=None).timestamp()) for s in stamps], dtype=np.int64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./dataset")
    ap.add_argument("--dst", default="./dataset_v2")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, "*.h5")))
    bad = 0
    for p in files:
        with h5py.File(p, "r") as f:
            d = {k: f[k][()] for k in f.keys()}
            attrs = dict(f.attrs)
        d["data_stamp"] = fix(d["data_stamp"]); d["label_stamp"] = fix(d["label_stamp"])
        t0 = datetime.datetime.fromtimestamp(int(d["data_stamp"][0]))
        t1 = datetime.datetime.fromtimestamp(int(d["label_stamp"][0]))
        if (t0.hour, t0.minute, t1.hour, t1.minute) != (0, 0, 0, 0):
            bad += 1
        with h5py.File(os.path.join(a.dst, os.path.basename(p)), "w") as g:
            for k, v in d.items(): g[k] = v
            for k, v in attrs.items(): g.attrs[k] = v
            g.attrs["stamp_convention"] = "naive local clock -> datetime.timestamp() (server local tz)"
    print(f"converted {len(files)} files -> {a.dst}; days not starting at 00:00: {bad}")

if __name__ == "__main__":
    main()
