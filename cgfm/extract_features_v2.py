#
# Frozen features for the downstream classification tasks (Shanghai T1D/T2D, complications; Colas T2D)
# from v2 checkpoints (train_v2.py) -- and also from A1 / exp11-type checkpoints for reference.
#
# Output is identical in format to extract_features.py: one h5 per source day file with key "feature",
# so classification.py runs unchanged (it averages the day features of each patient).
#
# What differs from extract_features.py
#   * The day files of the same recording are put back on one 15-min time axis, so a v2 model gets the
#     inputs it was trained with: personal profile of the previous 7 days, observation mask, and the
#     previous 7 days as hourly patches (long context). Only days BEFORE the day being encoded are used.
#     The first day of a recording therefore has no history (the model saw that case in training too).
#   * --no_history gives every day on its own (profile/long empty) -> isolates the effect of the history.
#   * --pool fine : mean of the 96 15-min token outputs (default, same as train_v2.features)
#     --pool all  : mean over the 15-min tokens and the observed hourly (long-context) tokens
#
# Recording id (days that belong together):
#   Shanghai  1001_0_20210730_(4)_0_0_1_1.h5  -> "1001_0_20210730"   (day index from the timestamps)
#   Colas     105_1_59_27.1_105_6.3_1168_FALSE_0.h5 -> "105_1_59_27.1_105_6.3_1168_FALSE"
#
# Time-of-day features use the local clock of this process, exactly as in training: run with
# TZ=Asia/Tokyo (as in z9_gpu_v2.sh). The script prints the distribution of the clock hour at which the
# day files start; Colas days should start around 00 h (if not, the timestamps were written in another
# time zone -- set TZ accordingly).
#
#   TZ=Asia/Tokyo python extract_features_v2.py --model_ckpt ./exp/v2_Full/best_model.pth \
#       --data_path ../2_Dataset_Classification_Shanghai/dataset --save_path ./feature_v2/Full/shanghai
#

import os
import re
import argparse
from collections import defaultdict, Counter

import h5py
import numpy as np
import torch

from cgm_series import time_of_day_features, L
from evaluate_horizon_curve import load_ckpt, _inputs

STEP = 900          # 15 min


def recording_id(stem):
    if "_(" in stem:                                   # Shanghai
        return stem.split("_(")[0]
    parts = stem.split("_")                            # Colas: last field is the day index
    return "_".join(parts[:-1]) if len(parts) > 1 and parts[-1].isdigit() else stem


def day_order_key(stem):
    m = re.search(r"_\((\d+)\)_", stem)
    if m:
        return int(m.group(1))
    tail = stem.split("_")[-1]
    return int(tail) if tail.isdigit() else 0


def read_day(path):
    with h5py.File(path, "r") as f:
        g = np.asarray(f["data"][()], dtype=np.float64).reshape(-1)
        st = np.asarray(f["data_stamp"][()], dtype=np.int64).reshape(-1)
    if len(g) != L or len(st) != L:
        raise ValueError(f"expected {L} points in {path}, got {len(g)}/{len(st)}")
    return g, st


def build_recording(files):
    """Place the day files of one recording on one 15-min axis. Returns seg dict and the end index
    (exclusive) of each day on that axis, plus the raw day arrays."""
    days = []
    for p in files:
        g, st = read_day(p)
        days.append((st[0], day_order_key(os.path.splitext(os.path.basename(p))[0]), p, g, st))
    days.sort(key=lambda d: (d[0], d[1]))
    t0 = days[0][0]
    offs = []
    last_end = -1
    for st0, _, _, _, _ in days:
        o = int(round((st0 - t0) / STEP))
        if o < last_end:                    # irregular stamps (e.g. ~5-min data taken every 3rd point):
            o = last_end                    # keep consecutive days contiguous, never overlapping
        offs.append(o)
        last_end = o + L
    n = last_end + L                        # + one day of padding for the (unused) decoder features
    g = np.full(n, np.nan)
    st = t0 + STEP * np.arange(n, dtype=np.int64)
    for o, (_, _, _, gd, sd) in zip(offs, days):
        g[o:o + L] = gd
        st[o:o + L] = sd
    seg = {"g": g, "st": st, "tf": time_of_day_features(st)}
    return seg, [(o + L, d[2], d[3], d[4]) for o, d in zip(offs, days)]


@torch.no_grad()
def features_batch(M, xs, lfs, lags, pool, device):
    model = M["model"]
    x = torch.from_numpy(np.stack(xs)).to(device)
    if M.get("v2"):
        lg = None
        if M["long_days"]:
            lg = (torch.from_numpy(np.stack(lfs)).to(device), torch.from_numpy(np.stack(lags)).to(device))
        if pool == "all" and lg is not None:
            mem, kpm = model.encode_tokens(*model.embed(x, lg))
            keep = (~kpm).float().unsqueeze(-1)
            return ((mem * keep).sum(1) / keep.sum(1).clamp_min(1)).cpu().numpy()
        return model.features(x, lg).cpu().numpy()
    return model.extract_features(x[:, :, :3], pooling="mean").cpu().numpy()     # A1 / exp11-type


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_ckpt", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--pool", default="fine", choices=["fine", "all"])
    ap.add_argument("--no_history", action="store_true", help="encode every day on its own")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    M = load_ckpt(a.model_ckpt, device)
    M["v2"] = torch.load(a.model_ckpt, map_location="cpu").get("model_type") == "v2"
    print(f"=> {a.model_ckpt}  v2={M['v2']}  profile_days={M['profile_days']}  mask={M['mask_channel']}  "
          f"long_days={M['long_days']}  pool={a.pool}  history={'off' if a.no_history else 'on'}")

    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.data_path) for f in fs
                   if f.endswith(".h5") and not f.startswith("."))
    if not files:
        raise RuntimeError(f"no .h5 files in {a.data_path}")
    groups = defaultdict(list)
    for p in files:
        key = os.path.splitext(os.path.basename(p))[0] if a.no_history else \
            recording_id(os.path.splitext(os.path.basename(p))[0])
        groups[key].append(p)
    print(f"=> {len(files)} day files in {len(groups)} recordings")

    os.makedirs(a.save_path, exist_ok=True)
    start_hours, hist_frac, n_saved = Counter(), [], 0
    buf = []

    def flush():
        nonlocal n_saved, buf
        if not buf:
            return
        F = features_batch(M, [b[1] for b in buf], [b[2] for b in buf], [b[3] for b in buf], a.pool, device)
        for (p, *_), f in zip(buf, F):
            if not np.all(np.isfinite(f)):
                raise RuntimeError(f"non-finite feature for {p}")
            out = os.path.join(a.save_path, os.path.splitext(os.path.basename(p))[0] + ".h5")
            with h5py.File(out, "w") as h:
                h["feature"] = f.astype(np.float32)
                h.attrs["source_file"] = os.path.basename(p)
        n_saved += len(buf)
        buf = []
        print(f"  saved {n_saved}/{len(files)}", end="\r", flush=True)

    for key in sorted(groups):
        seg, days = build_recording(groups[key])
        for t, p, gd, sd in days:
            if not np.all(np.isfinite(gd)):
                raise ValueError(f"NaN/Inf in {p}")
            x, _, lf, lag = _inputs(M, seg, t)
            # the day itself always comes from its own file (own glucose and own clock times)
            x[:, 0] = (gd - M["mean"]) / M["std"]
            x[:, 1:3] = time_of_day_features(sd)
            if M["profile_days"]:
                hist_frac.append(float(x[:, 4].mean()))
            start_hours[int(time_of_day_features_hour(sd[0]))] += 1
            buf.append((p, x, lf, lag))
            if len(buf) >= a.batch_size:
                flush()
    flush()
    print()
    print(f"=> saved {n_saved} feature files to {a.save_path}")
    if hist_frac:
        hf = np.array(hist_frac)
        print(f"=> profile coverage per day (share of the previous {M['profile_days']} days observed): "
              f"mean {hf.mean():.2f}, days with no history {np.mean(hf == 0):.0%}")
    top = ", ".join(f"{h:02d}h:{c}" for h, c in sorted(start_hours.items()))
    print(f"=> local clock hour at the first reading of each day file: {top}")


def time_of_day_features_hour(stamp):
    import time
    return time.localtime(int(stamp)).tm_hour


if __name__ == "__main__":
    main()
