#
# Train CGM forecaster v2 (rolling origins) on PHAGE / CGMacros
#
# Everything from train_rolling.py (A1) plus:
#   (1) amplitude-preserving loss combined with short-horizon weighting   --loss amp --hw_inv_locf
#   (3) personal profile input (same clock slot, previous N days)          --profile_days 7
#   (5) generative decoder trained with the energy score                   --noise_dim 16 --n_samples 8
#   GlucoFM-inspired:
#       previous days as 1-h patch tokens (7 days = 168 tokens)            --long_days 7
#       causal state/event (trend/residual) dual stream                    --state_event
#       JEPA-style masked latent prediction (auxiliary, for features)      --jepa
#       observation-mask channel                                           --mask_channel
#   temporal structure of sampled trajectories (to avoid step-to-step jitter):
#       variogram score                                                    --lambda_vs 1 --vs_max_lag 8
#       amplitude terms on the 1-h moving average                          --amp_smooth 4
#       matching of 15/30/60-min change distributions                      --lambda_inc 1 --inc_lags 1,2,4
#       hourly-correlated local decoder noise                              --noise_local_knots 25
#   personal excursion memory (past rises as tokens)                     --exc_tokens
#   personal meal-timing context (day-type profile, same weekday last week, rise intensity,
#       day-off / day-of-week)                                             --meal_context
#       CGM-aware augmentation (baseline wander, compression-like drops,
#       disconnection blocks, missing history)                             --augment
#
# Loss (normalised glucose units, horizon weights w_h):
#   deterministic : sum_h w_h Huber(pred_h, y_h)  [+ W1 + extrema if --loss amp]
#   generative    : Huber(mean of samples, y) + lambda_es * EnergyScore(samples, y) / sqrt(96)
#                   [+ W1 + extrema averaged over samples if --loss amp]
#   Energy score  : E||X - y||_w - 1/2 E||X - X'||_w  (strictly proper for whole trajectories:
#                   it rewards samples that are both accurate and as variable as reality)
#
# Example (GPU, from scratch, all components):
#   python train_v2.py --data_path ../1_Dataset_Foundation_Fukui/dataset_6_Add \
#       --save_dir ./exp/v2_full --n_folds 10 --fold 0 --profile_days 7 --mask_channel --augment \
#       --noise_dim 16 --n_samples 8 --loss amp --hw_inv_locf --ar_lags 24 \
#       --epochs 60 --samples_per_epoch 1000000 --batch_size 512 --lr 2e-4 --device cuda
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

from model_v2 import build_v2, load_compatible, make_ema_target, ema_update
from losses import distribution_wasserstein_loss, extrema_loss
from cgm_series import (L, load_segments, time_of_day_features, valid_origins, split_subjects,
                        personal_profile, hourly_patch_stats, long_context, LONG_FEATS,
                        meal_context, MEAL_FEATS, onset_match,
                        excursion_table, excursion_tokens, EXC_FEATS, EXC_MAX)
from train_rolling import horizon_weights, pick_device, estimate_mean_std
from plot_learning_curve import plot as plot_learning_curve


# ============================================================================ data
class WindowsV2(Dataset):
    """Rolling 24-h windows with optional profile / mask channels and CGM-aware augmentation."""

    def __init__(self, segs, ctx, mean, std, stride=1, profile_days=0, mask_channel=False,
                 augment=False, seed=0, long_days=0, midnight_only=False, meal=False, exc=False):
        self.ctx, self.mean, self.std = ctx, float(mean), float(std)
        self.long_days = long_days
        self.ls = []
        self.meal = meal
        self.mc = []
        self.exc = exc
        self.et = []
        self.profile_days, self.mask_channel, self.augment = profile_days, mask_channel, augment
        self.rng = np.random.default_rng(seed)
        self.g, self.tf, self.pf, self.pa, idx = [], [], [], [], []
        for s in segs:
            t = valid_origins(s["g"], ctx, L, stride, midnight_only=midnight_only, st=s["st"])
            if len(t) == 0:
                continue
            j = len(self.g)
            self.g.append(((s["g"] - self.mean) / self.std).astype(np.float32))
            self.tf.append(time_of_day_features(s["st"]))
            if profile_days:
                p, a = personal_profile(s["g"], profile_days)
                pn = np.where(np.isfinite(p), (p - self.mean) / self.std, 0.0).astype(np.float32)
                self.pf.append(pn); self.pa.append(a.astype(np.float32))
            if long_days:
                self.ls.append(hourly_patch_stats(s["g"], s["st"], self.mean, self.std))
            if meal:
                self.mc.append(meal_context(s["g"], s["st"], self.mean, self.std))
            if exc:
                self.et.append(excursion_table(s["g"], s["st"], self.mean, self.std))
            idx.append(np.stack([np.full(len(t), j), t], 1))
        self.idx = np.concatenate(idx) if idx else np.zeros((0, 2), dtype=np.int64)

    def __len__(self):
        return len(self.idx)

    # ---------------------------------------------------------------- augmentation (GlucoFM C.7)
    def _augment(self, xg, yg, mask, pa_in, pa_fut):
        rng, s = self.rng, self.std
        p_scale = 1.0
        order = rng.permutation(4)
        for a in order:
            if a == 0 and rng.random() < 0.25 * p_scale:          # baseline wander (input + target)
                amp = rng.uniform(5, 15) / s
                freq = rng.uniform(0.5, 2.0)
                ph = rng.uniform(0, 2 * np.pi)
                n = len(xg) + len(yg)
                wv = amp * np.sin(2 * np.pi * freq * np.arange(n) / n + ph).astype(np.float32)
                xg += wv[:len(xg)]; yg += wv[len(xg):]
                p_scale *= 0.25
            elif a == 1 and rng.random() < 0.10 * p_scale:        # compression-like drop (input only)
                ln = rng.integers(2, 5)
                st = rng.integers(0, len(xg) - ln - 2)
                mn = rng.uniform(0.4, 0.7)
                v = 1 - (1 - mn) * (1 - np.abs(np.linspace(-1, 1, ln)))
                raw = xg[st:st + ln] * s + self.mean
                xg[st:st + ln] = ((raw * v) - self.mean) / s
                p_scale *= 0.25
            elif a == 2 and rng.random() < 0.15 * p_scale:        # disconnection blocks (input only)
                for _ in range(rng.integers(1, 4)):
                    ln = rng.integers(1, 5)
                    st = rng.integers(1, len(xg) - ln - 2)
                    lo, hi = xg[st - 1], xg[st + ln]
                    xg[st:st + ln] = np.linspace(lo, hi, ln + 2)[1:-1]
                    mask[st:st + ln] = 0.0
                p_scale *= 0.25
            elif a == 3 and pa_in is not None and rng.random() < 0.10:   # no personal history
                pa_in[:] = 0.0; pa_fut[:] = 0.0
        return xg, yg, mask, pa_in, pa_fut

    def __getitem__(self, i):
        j, t = self.idx[i]
        g, tf = self.g[j], self.tf[j]
        xg = g[t - self.ctx:t].copy()
        yg = g[t:t + L].copy()
        mask = np.ones(self.ctx, dtype=np.float32)
        pin = pa_in = pfu = pa_fut = None
        if self.profile_days:
            pin = self.pf[j][t - self.ctx:t].copy(); pa_in = self.pa[j][t - self.ctx:t].copy()
            pfu = self.pf[j][t:t + L].copy(); pa_fut = self.pa[j][t:t + L].copy()
        if self.augment:
            xg, yg, mask, pa_in, pa_fut = self._augment(xg, yg, mask, pa_in, pa_fut)
        cols = [xg[:, None], tf[t - self.ctx:t]]
        fcols = [tf[t:t + L]]
        if self.profile_days:
            pin = np.where(pa_in > 0, pin, 0.0).astype(np.float32)
            pfu = np.where(pa_fut > 0, pfu, 0.0).astype(np.float32)
            cols += [pin[:, None], pa_in[:, None]]
            fcols += [pfu[:, None], pa_fut[:, None]]
        if self.mask_channel:
            cols += [mask[:, None]]
        if self.meal:
            mi, mf = self.mc[j][t - self.ctx:t].copy(), self.mc[j][t:t + L].copy()
            if self.augment and self.rng.random() < 0.10:     # occasionally no personal meal history
                mi[:, :5] = 0.0; mf[:, :5] = 0.0
            cols += [mi]; fcols += [mf]
        x = np.concatenate(cols, 1).astype(np.float32)
        ft = np.concatenate(fcols, 1).astype(np.float32)
        if self.long_days:
            lf, lag = long_context(self.ls[j], t, self.long_days)
            if self.augment and self.rng.random() < 0.10:      # occasionally hide all older days
                lf = lf.copy(); lf[lag > 0] = 0.0
        else:
            lf, lag = np.zeros((1, LONG_FEATS), np.float32), np.zeros(1, np.int64)
        if self.exc:
            ex, ep = excursion_tokens(self.et[j], t)
            if self.augment and self.rng.random() < 0.10:      # occasionally no excursion memory
                ep = np.ones_like(ep)
        else:
            ex, ep = np.zeros((1, EXC_FEATS), np.float32), np.ones(1, bool)
        return (torch.from_numpy(x), torch.from_numpy(ft), torch.from_numpy(yg.astype(np.float32)),
                torch.from_numpy(lf), torch.from_numpy(lag), torch.from_numpy(ex), torch.from_numpy(ep))


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(np.random.SeedSequence([torch.initial_seed() % 2**32, wid]))


# ============================================================================ losses
def weighted_huber(pred, y, w, beta=1.0):
    return (F.smooth_l1_loss(pred, y, reduction="none", beta=beta) * w).mean()


def energy_score(S, y, w):
    """S [B,M,H] samples, y [B,H], w [H] horizon weights -> mean energy score (weighted L2)."""
    S, y = S.float(), y.float()
    sw = w.sqrt()
    Sw, yw = S * sw, y.unsqueeze(1) * sw
    M = S.size(1)
    term1 = (Sw - yw).norm(dim=2).mean(1)                                   # E||X - y||
    d = torch.cdist(Sw, Sw)                                                  # [B,M,M]
    term2 = d.sum((1, 2)) / (M * (M - 1))                                    # E||X - X'||
    return (term1 - 0.5 * term2).mean()


def moving_average(v, k):
    """[N, H] -> [N, H-k+1] running mean over k steps (k <= 1: unchanged)."""
    if k <= 1:
        return v
    return F.avg_pool1d(v.unsqueeze(1), k, stride=1).squeeze(1)


def amp_terms(P, y, k, smooth=1):
    """W1 + extrema; P [B,H] or [B,M,H]. smooth > 1: computed on the k-step moving average, so that the
    daily range must be produced by meal-scale excursions rather than by step-to-step jitter."""
    if P.dim() == 3:
        B, M, H = P.shape
        P = P.reshape(B * M, H)
        y = y.repeat_interleave(M, 0)
    P, y = moving_average(P, smooth), moving_average(y.float(), smooth)
    return distribution_wasserstein_loss(P, y) + extrema_loss(P, y, k=min(k, P.size(1) // 4))


def variogram_score(S, y, max_lag=8, p=1.0):
    """Variogram score (Scheuerer & Hamill 2015) over pairs of time points up to max_lag steps apart,
    pair weights 1/lag (short lags matter most for roughness). Proper scoring rule that is sensitive to
    the temporal dependence of the sampled trajectories. S [B,M,H], y [B,H] (normalised units)."""
    S, y = S.float(), y.float()
    tot, wsum = 0.0, 0.0
    for l in range(1, max_lag + 1):
        vy = (y[:, l:] - y[:, :-l]).abs().add(1e-6).pow(p)                       # [B, H-l]
        vs = (S[:, :, l:] - S[:, :, :-l]).abs().add(1e-6).pow(p).mean(1)         # E_M |X_i - X_j|^p
        tot = tot + ((vy - vs) ** 2).mean() / l
        wsum += 1.0 / l
    return tot / wsum


def increment_terms(S, y, lags):
    """W1 between the distributions of l-step changes of every sampled trajectory and of the observed day."""
    B, M, H = S.shape
    yy = y.float().repeat_interleave(M, 0)
    SS = S.reshape(B * M, H)
    tot = 0.0
    for l in lags:
        tot = tot + distribution_wasserstein_loss(SS[:, l:] - SS[:, :-l], yy[:, l:] - yy[:, :-l])
    return tot / len(lags)


def shape_stats(S, y, k=8):
    """Roughness and slow-variability of sampled trajectories relative to the observed day.
    Returns sums over the batch of: mean|Δ| (samples), mean|Δ| (observed), SD of k-step moving average
    (samples, averaged over samples), same for observed."""
    S, y = S.float(), y.float()
    B, M, H = S.shape
    rs = torch.diff(S, dim=2).abs().mean((1, 2)).sum().item()
    ry = torch.diff(y, dim=1).abs().mean(1).sum().item()
    ss = moving_average(S.reshape(B * M, H), k).std(1).view(B, M).mean(1).sum().item()
    sy = moving_average(y, k).std(1).sum().item()
    return rs, ry, ss, sy


def compute_loss(model, x, ft, y, w, args, n_samples, long=None):
    out = {}
    if model.generative:
        S = model.sample(x, ft, n_samples, long=long).float()
        mean = S.mean(1)
        out["point"] = weighted_huber(mean, y, w)
        out["es"] = energy_score(S, y, w) / np.sqrt(L)
        loss = out["point"] + args.lambda_es * out["es"]
        if args.loss == "amp":
            out["amp"] = amp_terms(S, y, args.extrema_k, smooth=args.amp_smooth)
            loss = loss + args.lambda_amp * out["amp"]
        if args.lambda_inc > 0:
            # roughness matching: distribution of l-step changes of every sampled trajectory should
            # match that of the observed day (prevents spurious high-frequency jitter in the samples)
            out["inc"] = increment_terms(S, y, args.inc_lags)
            loss = loss + args.lambda_inc * out["inc"]
        if args.lambda_vs > 0:
            out["vs"] = variogram_score(S, y, args.vs_max_lag, args.vs_p)
            loss = loss + args.lambda_vs * out["vs"]
        return loss, mean, S, out
    pred = model(x, ft, long=long).float()
    out["point"] = weighted_huber(pred, y, w)
    loss = out["point"]
    if args.loss == "amp":
        out["amp"] = amp_terms(pred, y, args.extrema_k)
        loss = loss + args.lambda_amp * out["amp"]
    return loss, pred, None, out


def make_ctx(lf, lag, ex, ep, long_days, exc):
    """Context passed to the model as `long`: (hourly patches, lags, excursion tokens, their padding)."""
    if not long_days and not exc:
        return None
    return ((lf, lag) if long_days else (None, None)) + ((ex, ep) if exc else (None, None))


def to_dev(batch, device, long_days, exc=False):
    x, ft, y, lf, lag, ex, ep = [b.to(device, non_blocking=True) for b in batch]
    return x, ft, y, make_ctx(lf, lag, ex, ep, long_days, exc)


@torch.no_grad()
def init_shortcut_ridge(model, ds, p, device, n=20000, alpha=1.0, bs=512):
    """Closed-form start for the AR shortcut (per horizon: least squares of (y - last) on
    [Transformer delta, lags - last, last, sin, cos])."""
    model.eval()
    idx = np.random.default_rng(2).choice(len(ds), min(n, len(ds)), replace=False)
    Ds, Fs, Ts = [], [], []
    for i in range(0, len(idx), bs):
        b = [ds[j] for j in idx[i:i + bs]]
        x, ft, y, lf, lag, ex, ep = [torch.stack([t[q] for t in b]).to(device) for q in range(7)]
        lg = make_ctx(lf, lag, ex, ep, model.long_days, model.exc_tokens)
        _, delta, feat = model(x, ft, return_parts=True, long=lg)
        Ds.append(delta.cpu().double()); Fs.append(feat.cpu().double()); Ts.append(((model._to_log(y) - model._to_log(x[:, -1, 0:1])) if getattr(model, 'log_space', False)
                   else (y - x[:, -1, 0:1])).cpu().double())
    D, Fe, T = torch.cat(Ds), torch.cat(Fs), torch.cat(Ts)
    k = Fe.shape[1]
    gate, W, bias = torch.zeros(L, dtype=torch.float64), torch.zeros(L, k, dtype=torch.float64), torch.zeros(L, dtype=torch.float64)
    for h in range(L):
        X = torch.cat([D[:, h:h + 1], Fe], 1); Xm, tm = X.mean(0), T[:, h].mean(); Xc = X - Xm
        c = torch.linalg.solve(Xc.T @ Xc + alpha * torch.eye(k + 1, dtype=torch.float64), Xc.T @ (T[:, h] - tm))
        gate[h], W[h], bias[h] = c[0], c[1:], tm - Xm @ c
    model.ar_gate.copy_(gate.float()); model.ar.weight.copy_(W.float()); model.ar.bias.copy_(bias.float())
    print(f" => AR shortcut least-squares init: gate 15m {gate[0]:.2f} 1h {gate[3]:.2f} 4h {gate[15]:.2f} 24h {gate[-1]:.2f}",
          flush=True)


@torch.no_grad()
def evaluate(model, loader, device, std, w, args):
    model.eval()
    state = torch.get_rng_state()
    torch.manual_seed(1234)                       # identical noise draws every epoch
    ae = torch.zeros(L); n = 0; tot = 0.0; sd_p = 0.0; sd_y = 0.0; sh = np.zeros(4); rise = []
    for batch in loader:
        x, ft, y, lg = to_dev(batch, device, args.long_days, args.exc_tokens)
        loss, point, S, _ = compute_loss(model, x, ft, y, w, args, args.n_samples_val, long=lg)
        tot += loss.item() * len(x)
        ae += (point - y).abs().sum(0).cpu() * std
        one = S[:, 0] if S is not None else point          # amplitude of ONE trajectory
        sd_p += one.std(1).sum().item(); sd_y += y.std(1).sum().item()
        if S is not None:
            sh += np.array(shape_stats(S, y))
            if len(rise) < 40:                      # peak timing on the first ~40 batches (CPU, numpy)
                Sm = (S.float().cpu().numpy() * std + args._mean)
                Ym = (y.float().cpu().numpy() * std + args._mean)
                rise.append(onset_match(Sm, Ym))
        n += len(x)
    torch.set_rng_state(state)
    shape = {"rough_ratio": sh[0] / max(sh[1], 1e-9), "slow_sd_ratio": sh[2] / max(sh[3], 1e-9)} if sh[1] > 0 else {}
    if rise:
        shape["rise_hit_rate"] = float(np.mean([r["rise_hit_rate"] for r in rise]))
        shape["rise_precision"] = float(np.mean([r["rise_precision"] for r in rise]))
    return tot / n, (ae / n).numpy(), sd_p / max(sd_y, 1e-9), shape


def shape_txt(shp):
    t = f" | roughness {shp['rough_ratio']:.2f} slow-SD {shp['slow_sd_ratio']:.2f}" if shp else ""
    if "rise_hit_rate" in shp:
        t += f" rise hit {shp['rise_hit_rate']:.2f} prec {shp['rise_precision']:.2f}"
    return t


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--data_format", default="auto", choices=["auto", "csv", "segment_h5", "pairs"])
    ap.add_argument("--subject_map", default=None)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--init_ckpt", default=None, help="optional: exp11 / A1 / v2 checkpoint to start from")
    ap.add_argument("--ctx", type=int, default=96)
    ap.add_argument("--stride", type=int, default=1)
    # model components
    ap.add_argument("--ar_lags", type=int, default=24)
    ap.add_argument("--ar_init", default="ridge", choices=["ridge", "zero", "keep"],
                    help="ridge: least-squares start (skipped if the shortcut was loaded from --init_ckpt "
                         "unless --force_ar_init)")
    ap.add_argument("--force_ar_init", action="store_true")
    ap.add_argument("--ar_lr_mult", type=float, default=50.0)
    ap.add_argument("--new_lr_mult", type=float, default=1.0,
                    help="learning-rate multiplier for the meal-context and excursion-memory modules")
    ap.add_argument("--profile_days", type=int, default=7, help="0 = off")
    ap.add_argument("--mask_channel", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--noise_dim", type=int, default=16, help="0 = deterministic decoder")
    ap.add_argument("--noise_dim_local", type=int, default=4)
    ap.add_argument("--n_samples", type=int, default=8, help="trajectories per window during training")
    ap.add_argument("--n_samples_val", type=int, default=8)
    ap.add_argument("--long_days", type=int, default=0, help="previous days as 1-h patch tokens (0 = off; 7 = 168 tokens)")
    ap.add_argument("--state_event", action="store_true", help="causal state/event (trend/residual) dual stream")
    ap.add_argument("--jepa", action="store_true", help="JEPA-style masked latent prediction as auxiliary loss")
    ap.add_argument("--lambda_jepa", type=float, default=1.0)
    ap.add_argument("--jepa_frac", type=float, default=0.5, help="fraction of each batch used for the JEPA loss")
    ap.add_argument("--ema_start", type=float, default=0.996)
    # loss
    ap.add_argument("--loss", default="amp", choices=["huber", "amp"])
    ap.add_argument("--lambda_amp", type=float, default=1.0)
    ap.add_argument("--lambda_inc", type=float, default=0.0,
                    help="weight of the increment (roughness) matching term for sampled trajectories (0 = off)")
    ap.add_argument("--inc_lags", type=lambda s: [int(v) for v in s.split(",")], default=[1],
                    help="lags (in 15-min steps) for the increment matching term, e.g. 1,2,4")
    ap.add_argument("--lambda_vs", type=float, default=0.0, help="weight of the variogram score (0 = off)")
    ap.add_argument("--vs_max_lag", type=int, default=8, help="variogram score: pairs up to this many steps apart")
    ap.add_argument("--vs_p", type=float, default=1.0)
    ap.add_argument("--amp_smooth", type=int, default=1,
                    help="compute the amplitude terms on a k-step moving average (1 = raw values, as before)")
    ap.add_argument("--noise_local_knots", type=int, default=0,
                    help="local decoder noise drawn at K knots and interpolated (25 = hourly); 0 = independent per step")
    ap.add_argument("--meal_context", action="store_true",
                    help="personal meal-timing context: same-day-type profile, same weekday last week, "
                         "rise intensity at each clock time on previous days, day-off flag, day of week")
    ap.add_argument("--exc_tokens", action="store_true",
                    help="personal excursion memory: every meal-like rise of the previous 13 days (time, day type, "
                         "height, rise time, fall time, shape) as a token the decoder can attend to")
    ap.add_argument("--level_norm", action="store_true",
                    help="per-person level normalisation (RevIN-style shift by the 7-day profile mean)")
    ap.add_argument("--log_space", action="store_true",
                    help="model works on log glucose internally (inputs/outputs unchanged)")
    ap.add_argument("--hyper_weight", type=float, default=1.0,
                    help="sampling weight of training windows whose 48-h span exceeds --hyper_thr (1 = off)")
    ap.add_argument("--hyper_thr", type=float, default=180.0)
    ap.add_argument("--hyper_frac", type=float, default=0.0,
                    help=">0: a window counts as hyperglycaemic when this fraction of its 48-h span is above "
                         "--hyper_thr (0: when any reading is above it)")
    ap.add_argument("--dec_mix", type=int, default=0,
                    help="kernel of a depthwise temporal convolution over decoder outputs (0 = off)")
    ap.add_argument("--lambda_es", type=float, default=1.0)
    ap.add_argument("--extrema_k", type=int, default=10)
    ap.add_argument("--hw_tau", type=float, default=0.0)
    ap.add_argument("--hw_inv_locf", action="store_true")
    # split / schedule
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--n_folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--subject_frac", type=float, default=1.0)
    ap.add_argument("--split_seed", type=int, default=None,
                    help="seed of the subject split (default: --seed). Keep it fixed when replicating with other --seed")
    ap.add_argument("--equal_budget", action="store_true",
                    help="draw --samples_per_epoch windows per epoch even if the training set has fewer "
                         "(sampling with replacement), so that runs on less data get the same number of updates")
    ap.add_argument("--midnight_only", action="store_true",
                    help="train only on forecasts issued at 00:00 (GluFormer-style day-to-day setting); "
                         "validation still uses all origins so model selection is comparable")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--samples_per_epoch", type=int, default=1_000_000)
    ap.add_argument("--max_val_windows", type=int, default=50_000)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="bf16 mixed precision on CUDA (less memory, faster)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    device = pick_device(args.device)
    print(f" => device {device}", flush=True)

    segs = load_segments(args.data_path, args.data_format, args.subject_map)
    tr_s, va_s, te_s = split_subjects([s["subject"] for s in segs], args.val_frac, args.n_folds, args.fold,
                                      args.seed if args.split_seed is None else args.split_seed,
                                      args.subject_frac)
    tr = [s for s in segs if s["subject"] in tr_s]
    va = [s for s in segs if s["subject"] in va_s]
    print(f" => subjects train {len(tr_s)} / val {len(va_s)} / test {len(te_s)}", flush=True)

    ck = torch.load(args.init_ckpt, map_location="cpu") if args.init_ckpt else None
    if ck is not None:
        mean, std = float(ck["mean"]), float(ck["std"])
    else:
        mean, std = estimate_mean_std(tr)
    print(f" => normalisation mean={mean:.3f} std={std:.3f}", flush=True)
    args._mean = float(mean); args._std = float(std)

    kw = dict(profile_days=args.profile_days, mask_channel=args.mask_channel, long_days=args.long_days,
              meal=args.meal_context, exc=args.exc_tokens)
    tr_ds = WindowsV2(tr, args.ctx, mean, std, args.stride, augment=args.augment, seed=args.seed,
                      midnight_only=args.midnight_only, **kw)
    va_ds = WindowsV2(va, args.ctx, mean, std, 4, augment=False, **kw)
    if len(va_ds) > args.max_val_windows:
        va_ds.idx = va_ds.idx[np.random.default_rng(0).choice(len(va_ds), args.max_val_windows, replace=False)]
    print(f" => windows train {len(tr_ds):,} / val {len(va_ds):,}", flush=True)

    model = build_v2(vars(args)).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f" => model: {n_par / 1e6:.2f}M parameters | profile={args.profile_days}d mask={args.mask_channel} "
          f"generative={'noise ' + str(args.noise_dim) if args.noise_dim else 'off'} loss={args.loss} "
          f"long={args.long_days}d state_event={args.state_event} jepa={args.jepa}", flush=True)
    ar_loaded = False
    if ck is not None:
        loaded, skipped = load_compatible(model, ck["model_state_dict"])
        ar_loaded = any(k.startswith("ar.weight") for k in loaded)
        print(f" => initialised from {args.init_ckpt}: {len(loaded)} tensors loaded"
              + (f"; not loaded: {skipped}" if skipped else ""), flush=True)
    model.to(device)
    if args.ar_lags > 0 and args.ar_init == "ridge" and (not ar_loaded or args.force_ar_init):
        init_shortcut_ridge(model, tr_ds if not args.augment else
                            WindowsV2(tr[: max(1, len(tr) // 5)], args.ctx, mean, std, 4, **kw), args.ar_lags, device)

    w = horizon_weights(args.hw_tau)
    if args.hw_inv_locf:
        rs = np.random.default_rng(1).choice(len(va_ds), min(20000, len(va_ds)), replace=False)
        err = np.zeros(L)
        for i in rs:
            x, _, y = va_ds[i][:3]
            err += np.abs(y.numpy() - x[-1, 0].item())
        err = err / len(rs) + 0.02
        w = w * torch.from_numpy((1.0 / err).astype(np.float32)); w = w / w.mean()
        print(f" => inverse-LOCF horizon weights: 15m {w[0]:.2f}, 1h {w[3]:.2f}, 4h {w[15]:.2f}, 24h {w[-1]:.2f}",
              flush=True)
    w = w.to(device)

    is_new = lambda n: n.startswith("exc_") or n.startswith("meal_")
    ar_p = [p for n, p in model.named_parameters() if n.startswith("ar")]
    new_p = [p for n, p in model.named_parameters() if is_new(n)]
    other = [p for n, p in model.named_parameters() if not n.startswith("ar") and not is_new(n)]
    groups = [{"params": other, "lr": args.lr}]
    if ar_p:
        groups.append({"params": ar_p, "lr": args.lr * args.ar_lr_mult, "weight_decay": 0.0})
    if new_p:   # meal context / excursion memory (start at zero; need a larger step when fine-tuning)
        groups.append({"params": new_p, "lr": args.lr * args.new_lr_mult})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]

    target = make_ema_target(model) if args.jepa else None
    use_amp = bool(args.amp and device == "cuda")
    pin = device == "cuda"
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                       pin_memory=pin, persistent_workers=args.num_workers > 0)
    if args.hyper_weight != 1.0:   # oversample windows that contain hyperglycaemia (context or target)
        thr = (args.hyper_thr - mean) / std
        hyp = np.zeros(len(tr_ds), bool)
        bnd = np.searchsorted(tr_ds.idx[:, 0], np.arange(len(tr_ds.g) + 1))   # idx is ordered by segment
        for j, gj in enumerate(tr_ds.g):
            sel = slice(bnd[j], bnd[j + 1])
            if bnd[j] == bnd[j + 1]:
                continue
            win = args.ctx + L
            t0 = tr_ds.idx[sel, 1] - args.ctx                                   # window = g[t0 : t0 + win]
            if args.hyper_frac > 0:
                c = np.r_[0, np.cumsum(np.isfinite(gj) & (np.nan_to_num(gj, nan=-np.inf) > thr))]
                hyp[sel] = (c[t0 + win] - c[t0]) / win >= args.hyper_frac
            else:
                gz = np.where(np.isfinite(gj), gj, -np.inf)
                pad = np.concatenate([gz, np.full(win, -np.inf, np.float32)])
                rm = np.lib.stride_tricks.sliding_window_view(pad, win).max(1)  # max over g[i : i + win]
                hyp[sel] = rm[t0] > thr
        wts = np.where(hyp, args.hyper_weight, 1.0)
        print(f" => hyperglycaemia oversampling: {hyp.mean() * 100:.1f}% of windows flagged (>{args.hyper_thr:.0f} mg/dL, frac {args.hyper_frac}); "
              f"share after weighting {(wts * hyp).sum() / wts.sum() * 100:.1f}%", flush=True)
        n_per_epoch = args.samples_per_epoch if args.equal_budget else min(args.samples_per_epoch, len(tr_ds))
        sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(wts), num_samples=n_per_epoch, replacement=True)
    elif args.equal_budget:          # same number of updates per epoch even when there are few windows
        n_per_epoch = args.samples_per_epoch
        sampler = torch.utils.data.RandomSampler(tr_ds, replacement=len(tr_ds) < n_per_epoch, num_samples=n_per_epoch)
    else:
        n_per_epoch = min(args.samples_per_epoch, len(tr_ds))
        sampler = torch.utils.data.RandomSampler(tr_ds, replacement=False, num_samples=n_per_epoch)
    ld = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                    pin_memory=pin, drop_last=True, persistent_workers=args.num_workers > 0,
                    worker_init_fn=worker_init if args.num_workers > 0 else None)
    n_batches = n_per_epoch // args.batch_size
    total_steps = n_batches * args.epochs
    warm = n_batches * args.warmup_epochs

    def set_lr(step):
        f = min(1.0, (step + 1) / max(1, warm)) if warm else 1.0
        f *= 0.5 * (1 + np.cos(np.pi * min(1.0, step / max(1, total_steps))))   # cosine decay
        f = max(f, 0.05)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f

    def save(epoch, v, mae):
        torch.save({"model_state_dict": model.state_dict(), "mean": mean, "std": std, "ctx": args.ctx,
                    "ar_lags": args.ar_lags, "model_type": "v2", "config": vars(args), "epoch": epoch,
                    "best_val": v, "val_mae_by_horizon": mae.tolist(),
                    "train_subjects": sorted(map(str, tr_s)), "val_subjects": sorted(map(str, va_s)),
                    "test_subjects": sorted(map(str, te_s))}, os.path.join(args.save_dir, "best_model.pth"))

    def row_of(ep, tr_loss, v, mae, sdr, sec, shape=None):
        return dict(epoch=ep, train_loss=tr_loss, val_loss=v, sec=sec, val_sd_ratio=sdr,
                    **{f"val_{k}": v_ for k, v_ in (shape or {}).items()},
                    **{f"val_mae_{m}min": mae[m // 15 - 1] for m in (15, 30, 60, 120, 240, 480, 1440)},
                    val_mae_mean=mae.mean())

    v, mae, sdr, shp = evaluate(model, va_ld, device, std, w, args)
    print(f"Epoch 000 (before training) | val {v:.4f} | MAE 15m {mae[0]:.2f} 1h {mae[3]:.2f} 4h {mae[15]:.2f} "
          f"24h-mean {mae.mean():.2f} | SD ratio {sdr:.2f}" + shape_txt(shp), flush=True)
    hist = [dict(row_of(0, float("nan"), v, mae, sdr, 0.0, shp), selected=True)]
    best, bad, step = v, 0, 0
    save(0, v, mae)
    pd.DataFrame(hist).to_csv(os.path.join(args.save_dir, "history.csv"), index=False)
    print(f" => {n_batches} batches per epoch (batch {args.batch_size}, {args.n_samples if args.noise_dim else 1} "
          f"sample(s) per window)", flush=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); run = 0.0; nb = 0
        for batch in ld:
            set_lr(step); step += 1
            x, ft, y, lg = to_dev(batch, device, args.long_days, args.exc_tokens)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, _, _, parts = compute_loss(model, x, ft, y, w, args, args.n_samples, long=lg)
                if args.jepa:
                    nj = max(1, int(len(x) * args.jepa_frac))
                    lgj = tuple(None if v is None else v[:nj] for v in lg) if lg is not None else None
                    parts["jepa"] = model.jepa_loss(x[:nj], lgj, target)
                    loss = loss + args.lambda_jepa * parts["jepa"]
            loss = loss.float()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if target is not None:      # EMA momentum: cosine from ema_start to 1.0 (GlucoFM)
                m = 1 - (1 - args.ema_start) * 0.5 * (1 + np.cos(np.pi * min(1.0, step / max(1, total_steps))))
                ema_update(target, model, m)
            run += loss.item(); nb += 1
            if args.log_every and nb % args.log_every == 0:
                el = time.time() - t0
                print(f"  epoch {ep:03d} batch {nb}/{n_batches} | loss {run / nb:.4f} "
                      + " ".join(f"{k} {v_.item():.4f}" for k, v_ in parts.items())
                      + f" | {el / 60:.1f} min, ~{el / nb * (n_batches - nb) / 60:.1f} min left", flush=True)
        v, mae, sdr, shp = evaluate(model, va_ld, device, std, w, args)
        improved = v < best - 1e-6
        hist.append(dict(row_of(ep, run / max(nb, 1), v, mae, sdr, time.time() - t0, shp), selected=improved))
        pd.DataFrame(hist).to_csv(os.path.join(args.save_dir, "history.csv"), index=False)
        print(f"Epoch {ep:03d} | train {run / max(nb, 1):.4f} | val {v:.4f} | MAE 15m {mae[0]:.2f} 1h {mae[3]:.2f} "
              f"4h {mae[15]:.2f} 24h-mean {mae.mean():.2f} | SD ratio {sdr:.2f}" + shape_txt(shp)
              + f" | {(time.time() - t0) / 60:.1f} min",
              flush=True)
        try:
            plot_learning_curve([args.save_dir], [os.path.basename(os.path.normpath(args.save_dir))],
                                os.path.join(args.save_dir, "learning_curve"))
        except Exception as e:
            print("  (learning curve not drawn:", e, ")")
        if improved:
            best, bad = v, 0
            save(ep, v, mae)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True); break
    sel = [r["epoch"] for r in hist if r.get("selected")][-1]
    print(f"best val loss {best:.5f} at epoch {sel}", flush=True)


if __name__ == "__main__":
    main()
