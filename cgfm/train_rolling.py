#
# Train the CGM forecaster on windows that start at ANY time of day
# (rolling origins) for short- to long-horizon forecasting.
#
# Differences from train_base_model.py (exp11):
#   * windows are cut from continuous series at every 15-min step (--stride 1),
#     not only at midnight -> the model learns to forecast from any origin
#   * context length is configurable (--ctx, default 96 = 24 h)
#   * loss: Huber (default) or the original amplitude-preserving loss, optionally
#     with horizon weights that emphasise the first hours (--hw_tau)
#   * subject-level train/val(/test) split, optionally K-fold (--n_folds/--fold)
#   * optional linear AR shortcut for the first hours (--ar_lags, default 8; 0 = off)
#   * runs on CUDA, Apple Silicon (MPS) or CPU
#
# The checkpoint stores everything evaluate_horizon_curve.py needs
# (ctx, mean/std, train/val/test subjects, config).
#
# Examples
#   # PHAGE pretraining, start from exp11, Huber + horizon weights
#   python train_rolling.py --data_path ../1_Dataset_Foundation_Fukui/dataset_6_Add \
#       --init_ckpt ./exp/exp11/best_model.pth --save_dir ./exp/roll_huber_hw --loss huber --hw_tau 16
#
#   # CGMacros only, from scratch, fold 0 of 5 (no-pretraining control)
#   python train_rolling.py --data_path ../7_Dataset_Prediction_CGMacros/dataset_v2 \
#       --save_dir ./exp/cgmacros_scratch_f0 --n_folds 5 --fold 0 --epochs 60 --samples_per_epoch 20000
#

import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model_rolling import build_model
from losses import distribution_wasserstein_loss, extrema_loss
from plot_learning_curve import plot as plot_learning_curve
from cgm_series import L, load_segments, time_of_day_features, valid_origins, split_subjects


# --------------------------------------------------------------------------- data
class RollingWindows(Dataset):
    def __init__(self, segs, ctx, mean, std, stride=1, midnight_only=False):
        self.ctx, self.mean, self.std = ctx, float(mean), float(std)
        self.g, self.tf, idx = [], [], []
        for k, s in enumerate(segs):
            t = valid_origins(s["g"], ctx, L, stride, midnight_only=midnight_only, st=s["st"])
            if len(t) == 0:
                continue
            j = len(self.g)
            self.g.append(((s["g"] - self.mean) / self.std).astype(np.float32))
            self.tf.append(time_of_day_features(s["st"]))
            idx.append(np.stack([np.full(len(t), j), t], 1))
        self.idx = np.concatenate(idx) if idx else np.zeros((0, 2), dtype=np.int64)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j, t = self.idx[i]
        g, tf = self.g[j], self.tf[j]
        x = np.concatenate([g[t - self.ctx:t, None], tf[t - self.ctx:t]], 1)
        return torch.from_numpy(x), torch.from_numpy(tf[t:t + L].copy()), torch.from_numpy(g[t:t + L].copy())


def estimate_mean_std(segs):
    v = np.concatenate([s["g"][np.isfinite(s["g"])] for s in segs])
    return float(v.mean()), float(v.std() + 1e-6)


# --------------------------------------------------------------------------- loss
def horizon_weights(tau, floor=0.1):
    if tau <= 0:
        return torch.ones(L)
    h = torch.arange(L, dtype=torch.float32)
    w = torch.exp(-h / tau) + floor
    return w / w.mean()


def loss_fn(pred, y, w, kind, lam_dist, lam_ext, k_ext, beta=1.0):
    hub = F.smooth_l1_loss(pred, y, reduction="none", beta=beta)        # [B,96]
    loss = (hub * w).mean()
    if kind == "amp":
        loss = loss + lam_dist * distribution_wasserstein_loss(pred, y) + lam_ext * extrema_loss(pred, y, k=k_ext)
    return loss


# --------------------------------------------------------------------------- utils
def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_init(model, path):
    sd = torch.load(path, map_location="cpu")["model_state_dict"]
    sd = {k: v for k, v in sd.items() if not k.endswith("pos.pe")}     # positional table depends on ctx; recomputed
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert all(m.endswith("pos.pe") or m.startswith("ar") for m in missing) and not unexpected, (missing, unexpected)


@torch.no_grad()
def evaluate(model, loader, device, std, w, args):
    model.eval()
    ae = torch.zeros(L); n = 0; tot = 0.0
    for x, ft, y in loader:
        x, ft, y = x.to(device), ft.to(device), y.to(device)
        p = model(x, ft)
        tot += loss_fn(p, y, w, args.loss, args.lambda_dist, args.lambda_ext, args.extrema_k).item() * len(x)
        ae += (p - y).abs().sum(0).cpu() * std
        n += len(x)
    mae = (ae / n).numpy()
    return tot / n, mae


@torch.no_grad()
def init_ar_ridge(model, ds, p, device, n=20000, alpha=1.0, bs=1024):
    """Closed-form start for the shortcut: for each horizon h, least-squares fit of
    (y_h - last) on [Transformer delta_h, lags - last, last, sin, cos]  -> gate_h, W_h, b_h."""
    model.eval()
    idx = np.random.default_rng(2).choice(len(ds), min(n, len(ds)), replace=False)
    Ds, Fs, Ts = [], [], []
    for i in range(0, len(idx), bs):
        b = [ds[j] for j in idx[i:i + bs]]
        x = torch.stack([t[0] for t in b]).to(device)
        ft = torch.stack([t[1] for t in b]).to(device)
        y = torch.stack([t[2] for t in b]).to(device)
        _, delta, feat = model(x, ft, return_parts=True)
        Ds.append(delta.cpu().double()); Fs.append(feat.cpu().double())
        Ts.append((y - x[:, -1, 0:1]).cpu().double())
    D, Fe, T = torch.cat(Ds), torch.cat(Fs), torch.cat(Ts)
    k = Fe.shape[1]
    gate, W, bias = torch.zeros(L, dtype=torch.float64), torch.zeros(L, k, dtype=torch.float64), torch.zeros(L, dtype=torch.float64)
    before, after = (T - D).abs().mean(0), torch.zeros(L, dtype=torch.float64)
    for h in range(L):
        X = torch.cat([D[:, h:h + 1], Fe], 1)
        Xm, tm = X.mean(0), T[:, h].mean()
        Xc = X - Xm
        reg = alpha * torch.eye(k + 1, dtype=torch.float64)
        c = torch.linalg.solve(Xc.T @ Xc + reg, Xc.T @ (T[:, h] - tm))
        gate[h], W[h], bias[h] = c[0], c[1:], tm - Xm @ c
        after[h] = (T[:, h] - (X @ c + bias[h])).abs().mean()
    model.ar_gate.copy_(gate.float()); model.ar.weight.copy_(W.float()); model.ar.bias.copy_(bias.float())
    print(f" => shortcut least-squares init (train windows, normalised MAE): 15m {before[0]:.3f}->{after[0]:.3f}, "
          f"1h {before[3]:.3f}->{after[3]:.3f}, 4h {before[15]:.3f}->{after[15]:.3f}, 24h {before[-1]:.3f}->{after[-1]:.3f}; "
          f"gate 15m {gate[0]:.2f} 1h {gate[3]:.2f} 4h {gate[15]:.2f} 24h {gate[-1]:.2f}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True, help="dataset_6_Add (csv), dataset_7_H5, or day-pair H5 dir")
    ap.add_argument("--data_format", default="auto", choices=["auto", "csv", "segment_h5", "pairs"])
    ap.add_argument("--subject_map", default=None, help="optional CSV flight_id,subject_id")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--init_ckpt", default=None, help="start from an existing checkpoint (e.g. exp11)")
    ap.add_argument("--ctx", type=int, default=96, help="context length in 15-min steps (96 = 24 h)")
    ap.add_argument("--stride", type=int, default=1, help="15-min steps between training origins")
    ap.add_argument("--midnight_only", action="store_true", help="reproduce exp11-style midnight windows")
    ap.add_argument("--ar_lags", type=int, default=8, help="linear AR shortcut on the last N readings (0 = off)")
    ap.add_argument("--ar_init", default="ridge", choices=["ridge", "zero"],
                    help="ridge = closed-form least-squares start for the AR shortcut (recommended)")
    ap.add_argument("--ar_lr_mult", type=float, default=50.0, help="learning-rate multiplier for the AR shortcut")
    ap.add_argument("--loss", default="huber", choices=["huber", "amp"])
    ap.add_argument("--hw_tau", type=float, default=0.0, help="horizon weight decay in steps (0 = uniform; 16 = 4 h)")
    ap.add_argument("--hw_inv_locf", action="store_true",
                    help="divide each horizon's loss by the typical error of last-value forecasting at that horizon "
                         "(estimated on training windows), so short horizons are not swamped by long ones")
    ap.add_argument("--lambda_dist", type=float, default=1.0)
    ap.add_argument("--lambda_ext", type=float, default=1.0)
    ap.add_argument("--extrema_k", type=int, default=10)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--n_folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--subject_frac", type=float, default=1.0, help="fraction of training subjects (scaling study)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--samples_per_epoch", type=int, default=500_000, help="random windows drawn per epoch")
    ap.add_argument("--max_val_windows", type=int, default=50_000)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=50, help="print progress every N batches (0 = off)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = pick_device(args.device)
    print(f" => device {device}")

    segs = load_segments(args.data_path, args.data_format, args.subject_map)
    tr_s, va_s, te_s = split_subjects([s["subject"] for s in segs], args.val_frac, args.n_folds, args.fold,
                                      args.seed, args.subject_frac)
    tr = [s for s in segs if s["subject"] in tr_s]
    va = [s for s in segs if s["subject"] in va_s]
    print(f" => subjects train {len(tr_s)} / val {len(va_s)} / test {len(te_s)}")

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu")
        mean, std = float(ck["mean"]), float(ck["std"])          # keep the initial model's normalisation
    else:
        mean, std = estimate_mean_std(tr)
    print(f" => normalisation mean={mean:.3f} std={std:.3f}")

    tr_ds = RollingWindows(tr, args.ctx, mean, std, args.stride, args.midnight_only)
    va_ds = RollingWindows(va, args.ctx, mean, std, 4, args.midnight_only)      # hourly origins for validation
    if len(va_ds) > args.max_val_windows:
        va_ds.idx = va_ds.idx[np.random.default_rng(0).choice(len(va_ds), args.max_val_windows, replace=False)]
    print(f" => windows train {len(tr_ds):,} / val {len(va_ds):,}")
    if len(tr_ds) == 0 or len(va_ds) == 0:
        raise RuntimeError("empty train or validation set")

    pin = device == "cuda"
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin,
                       persistent_workers=args.num_workers > 0)

    model = build_model(args.ctx, args.ar_lags).to(device)
    if args.init_ckpt:
        load_init(model, args.init_ckpt)
    if args.ar_lags > 0 and args.ar_init == "ridge":
        init_ar_ridge(model, tr_ds, args.ar_lags, device)
    ar_p = [p for n, p in model.named_parameters() if n.startswith("ar")]
    other = [p for n, p in model.named_parameters() if not n.startswith("ar")]
    groups = [{"params": other, "lr": args.lr}]
    if ar_p:   # the linear shortcut starts at 0 and needs O(1) weights: give it a larger step size
        groups.append({"params": ar_p, "lr": args.lr * args.ar_lr_mult, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    w = horizon_weights(args.hw_tau)
    if args.hw_inv_locf:
        rs = np.random.default_rng(1).choice(len(tr_ds), min(20000, len(tr_ds)), replace=False)
        err = np.zeros(L)
        for i in rs:
            x, _, y = tr_ds[i]
            err += np.abs(y.numpy() - x[-1, 0].item())
        err = err / len(rs) + 0.02          # in normalised units; floor avoids huge weights
        w = w * torch.from_numpy((1.0 / err).astype(np.float32))
        w = w / w.mean()
        print(f" => inverse-LOCF horizon weights: 15m {w[0]:.2f}, 1h {w[3]:.2f}, 4h {w[15]:.2f}, 24h {w[-1]:.2f}")
    w = w.to(device)

    def save(epoch, val_loss, mae):
        torch.save({"model_state_dict": model.state_dict(), "mean": mean, "std": std, "ctx": args.ctx, "ar_lags": args.ar_lags,
                    "epoch": epoch, "best_val": val_loss, "val_mae_by_horizon": mae.tolist(),
                    "model_type": "rolling_direct", "config": vars(args),
                    "train_subjects": sorted(map(str, tr_s)), "val_subjects": sorted(map(str, va_s)),
                    "test_subjects": sorted(map(str, te_s))},
                   os.path.join(args.save_dir, "best_model.pth"))

    v_loss, v_mae = evaluate(model, va_ld, device, std, w, args)
    print(f"Epoch 000 (before training) | val loss {v_loss:.4f} | MAE 15m {v_mae[0]:.2f} 1h {v_mae[3]:.2f} 4h {v_mae[15]:.2f} 24h-mean {v_mae.mean():.2f}", flush=True)
    best, bad = v_loss, 0
    hist = [dict(epoch=0, train_loss=float("nan"), val_loss=v_loss, sec=0.0,
                 **{f"val_mae_{m}min": v_mae[m // 15 - 1] for m in (15, 30, 60, 120, 240, 480, 1440)},
                 val_mae_mean=v_mae.mean(), selected=True)]
    pd.DataFrame(hist).to_csv(os.path.join(args.save_dir, "history.csv"), index=False)
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    save(0, v_loss, v_mae)

    n_per_epoch = min(args.samples_per_epoch, len(tr_ds))
    sampler = torch.utils.data.RandomSampler(tr_ds, replacement=False, num_samples=n_per_epoch)
    ld = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                    pin_memory=pin, drop_last=True, persistent_workers=args.num_workers > 0)
    n_batches = n_per_epoch // args.batch_size
    print(f" => {n_batches} batches per epoch (batch size {args.batch_size}); progress every {args.log_every} batches",
          flush=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run, nb = 0.0, 0
        for x, ft, y in ld:
            x, ft, y = x.to(device, non_blocking=True), ft.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = loss_fn(model(x, ft), y, w, args.loss, args.lambda_dist, args.lambda_ext, args.extrema_k)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item(); nb += 1
            if args.log_every and nb % args.log_every == 0:
                el = time.time() - t0
                eta = el / nb * (n_batches - nb)
                print(f"  epoch {ep:03d} batch {nb}/{n_batches} | loss {run / nb:.4f} | "
                      f"{el / 60:.1f} min elapsed, ~{eta / 60:.1f} min left in epoch", flush=True)
        v_loss, v_mae = evaluate(model, va_ld, device, std, w, args)
        row = dict(epoch=ep, train_loss=run / max(nb, 1), val_loss=v_loss, sec=time.time() - t0,
                   **{f"val_mae_{m}min": v_mae[m // 15 - 1] for m in (15, 30, 60, 120, 240, 480, 1440)},
                   val_mae_mean=v_mae.mean())
        row["selected"] = v_loss < best - 1e-6
        hist.append(row)
        pd.DataFrame(hist).to_csv(os.path.join(args.save_dir, "history.csv"), index=False)
        print(f"Epoch {ep:03d} | train {row['train_loss']:.4f} | val {v_loss:.4f} | MAE 15m {v_mae[0]:.2f} "
              f"1h {v_mae[3]:.2f} 4h {v_mae[15]:.2f} 24h-mean {v_mae.mean():.2f} | {row['sec'] / 60:.1f} min", flush=True)
        try:   # learning curve, refreshed every epoch
            plot_learning_curve([args.save_dir], [os.path.basename(os.path.normpath(args.save_dir))],
                                os.path.join(args.save_dir, "learning_curve"))
        except Exception as e:
            print("  (learning curve not drawn:", e, ")")
        if v_loss < best - 1e-6:
            best, bad = v_loss, 0
            save(ep, v_loss, v_mae)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop"); break
    sel = [r["epoch"] for r in hist if r.get("selected")][-1]
    print(f"best val loss {best:.5f} at epoch {sel}; learning curve: "
          f"{os.path.join(args.save_dir, 'learning_curve.pdf')}")


if __name__ == "__main__":
    main()
