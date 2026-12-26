#
# Frozen day-level features for the readout study (A1-A3), from v2 checkpoints.
# One h5 per source day file under <save_path>, with several keys:
#   fine : mean of the 96 15-min token outputs                (= extract_features_v2 --pool fine)
#   all  : mean over 15-min tokens and observed hourly tokens  (= extract_features_v2 --pool all)
#   gen  : summaries of n_samples trajectories SAMPLED for the next 24 h from the end of the day
#          (11 daily CGM metrics averaged over samples + across-sample SD of mean, SD and TIR)
#   obs  : the same 11 daily CGM metrics of the observed day itself (classical CGM-metric control)
# Inputs are built exactly as in extract_features_v2.py (history = previous days of the recording).
#
#   TZ=Asia/Tokyo python extract_features_v3.py --model_ckpt ./exp/v2_Full/best_model.pth \
#       --data_path ../2_Dataset_Classification_Shanghai/dataset_h5 --save_path ./feature_v3/Full/shanghai
#
import os
import argparse
from collections import defaultdict

import h5py
import numpy as np
import torch

from cgm_series import time_of_day_features
from evaluate_horizon_curve import load_ckpt, _inputs
from extract_features_v2 import recording_id, build_recording

METRICS = ["mean", "sd", "cv", "tir", "tar180", "tar250", "tbr70", "max", "min", "rough", "range"]


def day_metrics(x):
    """x [..., T] in mg/dL -> [..., 11]."""
    m = x.mean(-1)
    sd = x.std(-1, ddof=1)
    return np.stack([m, sd, sd / m, ((x >= 70) & (x <= 180)).mean(-1), (x > 180).mean(-1),
                     (x > 250).mean(-1), (x < 70).mean(-1), x.max(-1), x.min(-1),
                     np.abs(np.diff(x, axis=-1)).mean(-1), x.max(-1) - x.min(-1)], -1)


@torch.no_grad()
def batch_feats(M, xs, fs, lfs, lags, n_samples, device):
    model = M["model"]
    x = torch.from_numpy(np.stack(xs)).to(device)
    f = torch.from_numpy(np.stack(fs)).to(device)
    lg = None
    if M["long_days"]:
        lg = (torch.from_numpy(np.stack(lfs)).to(device), torch.from_numpy(np.stack(lags)).to(device))
    mem, kpm = model.encode_tokens(*model.embed(x, lg))
    fine = mem[:, :x.size(1)].mean(1)
    if kpm is not None:
        keep = (~kpm).float().unsqueeze(-1)
        allp = (mem * keep).sum(1) / keep.sum(1).clamp_min(1)
    else:
        allp = mem.mean(1)
    S = model.sample(x, f, n_samples, long=lg).cpu().numpy() * M["std"] + M["mean"]   # [B, n, 96]
    dm = day_metrics(S)                                                                 # [B, n, 11]
    gen = np.concatenate([dm.mean(1), dm[:, :, [0, 1, 3]].std(1)], 1)
    return fine.cpu().numpy(), allp.cpu().numpy(), gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_ckpt", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--n_samples", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=128)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    M = load_ckpt(a.model_ckpt, device)
    if not M.get("generative"):
        raise RuntimeError("gen features need a generative checkpoint")

    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.data_path) for f in fs
                   if f.endswith(".h5") and not f.startswith("."))
    groups = defaultdict(list)
    for p in files:
        groups[recording_id(os.path.splitext(os.path.basename(p))[0])].append(p)
    os.makedirs(a.save_path, exist_ok=True)
    buf, n_saved = [], 0

    def flush():
        nonlocal buf, n_saved
        if not buf:
            return
        fine, allp, gen = batch_feats(M, *[[b[i] for b in buf] for i in range(1, 5)], a.n_samples, device)
        for k, (p, *_rest) in enumerate(buf):
            obs = day_metrics(buf[k][5][None])[0]
            out = os.path.join(a.save_path, os.path.splitext(os.path.basename(p))[0] + ".h5")
            with h5py.File(out, "w") as h:
                for key, v in (("fine", fine[k]), ("all", allp[k]), ("gen", gen[k]), ("obs", obs)):
                    if not np.all(np.isfinite(v)):
                        raise RuntimeError(f"non-finite {key} for {p}")
                    h[key] = v.astype(np.float32)
        n_saved += len(buf)
        buf = []

    for key in sorted(groups):
        seg, days = build_recording(groups[key])
        for t, p, gd, sd in days:
            x, fut, lf, lag = _inputs(M, seg, t)
            x[:, 0] = (gd - M["mean"]) / M["std"]
            x[:, 1:3] = time_of_day_features(sd)
            buf.append((p, x, fut, lf, lag, gd))
            if len(buf) >= a.batch_size:
                flush()
    flush()
    print(f"=> {a.model_ckpt}: saved {n_saved} day files to {a.save_path}")


if __name__ == "__main__":
    main()
