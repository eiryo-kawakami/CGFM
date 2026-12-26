#
# CGFM sampling with hourly-correlated local decoder noise, using the SAME trained weights (mJEPA, 3 seeds).
# The local noise vector (4 dims per forecast step) is drawn at K knots (25 = hourly) and linearly interpolated
# to the 96 steps, instead of being drawn independently at every 15-min step (model_v2.local_noise). Nothing is
# retrained; only the noise used at generation changes.
#
# For each evaluation set and seed: point forecasts (mean of 32 samples) at all evaluation origins and 16 raw
# trajectories at the midnight origins, for knots = 0 (as trained) and knots = 25.
#
#   TZ=Asia/Tokyo python paper_cell/sample_corrnoise.py [--sets CGMacros PHAGEtest] [--knots 0 25]
#
# Output: <eval_dir>/corrnoise/forecasts_k<K>.npz  (keys: <run> = point forecasts, <run>_mid = midnight samples)
#
import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.chdir(os.path.dirname(HERE))
from cgm_series import load_segments, time_of_day_features  # noqa: E402
from evaluate_horizon_curve import load_ckpt, fc_model  # noqa: E402

SETS = {"CGMacros": ("./eval_v2_CGMacros", "../7_Dataset_Prediction_CGMacros/dataset_v2"),
        "PHAGEtest": ("./eval_v2_PHAGEtest", "../1_Dataset_Foundation_Fukui/dataset_6_Add"),
        "PHAGEval": ("./eval_v2_PHAGEval", "../1_Dataset_Foundation_Fukui/dataset_6_Add")}
RUNS = {"mJEPA": "./exp/v2_mJEPA/best_model.pth", "mJEPA_s2": "./exp/v2_mJEPA_s2/best_model.pth",
        "mJEPA_s3": "./exp/v2_mJEPA_s3/best_model.pth"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--knots", nargs="+", type=int, default=[0, 25])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name in a.sets:
        d, path = SETS[name]
        o = pd.read_csv(os.path.join(d, "origins.csv"))
        segs = load_segments(path)
        keep = set(o.segment)
        segs = [s for s in segs if s["name"] in keep]
        for s in segs:
            s["tf"] = time_of_day_features(s["st"])
        by = {s["name"]: k for k, s in enumerate(segs)}
        orig = [(by[n], int(t)) for n, t in zip(o.segment, o.origin_index)]
        minute = pd.to_datetime(o.origin_time).dt.minute.values
        is_mid = (o.origin_hour.values == 0) & (minute < 15)
        Y = np.load(os.path.join(d, "forecasts.npz"))["y"]
        os.makedirs(os.path.join(d, "corrnoise"), exist_ok=True)
        for K in a.knots:
            out = {}
            for run, ck in RUNS.items():
                M = load_ckpt(ck, dev)
                M["model"].noise_local_knots = K
                P, smp = fc_model(M, segs, orig, dev, n_samples=32, keep_samples=is_mid, n_keep=16)
                out[run] = P.astype(np.float32); out[run + "_mid"] = smp.astype(np.float32)
                rough = np.abs(np.diff(smp, axis=-1)).mean()
                print(f"{name} knots={K} {run}: MAE all-h {np.abs(P - Y).mean():.3f}  "
                      f"sample roughness {rough:.2f}  (observed {np.abs(np.diff(Y[is_mid], axis=-1)).mean():.2f})",
                      flush=True)
            out["origin_index_mid"] = np.where(is_mid)[0]
            np.savez_compressed(os.path.join(d, "corrnoise", f"forecasts_k{K}.npz"), **out)


if __name__ == "__main__":
    main()
