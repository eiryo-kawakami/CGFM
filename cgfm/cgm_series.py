#
# Continuous CGM series loading + rolling-window sampling
#
# Supported inputs (format detected automatically, or force with fmt=...):
#   csv          PHAGE 1_Dataset_Foundation_Fukui/dataset_6_Add/*.csv
#                (columns ID, GLU, TIME, TIME STAMP; one file per continuous segment)
#   segment_h5   PHAGE dataset_7_H5/*.h5 (keys data [1,N], stamp [1,N])
#   pairs        day-pair H5 files (data/label/data_stamp/label_stamp), e.g. CGMacros dataset_v2
#                or PHAGE dataset/; consecutive days are stitched back together per subject
#
# Every series is a 15-min grid; NaN marks a missing point. Windows containing NaN are never used.
#
# Subject grouping (for train/val/test splits):
#   csv        -> ID column (in PHAGE this is the sensor "flight" id; if one person wore several
#                 sensors, pass subject_map = CSV with columns flight_id,subject_id to group them)
#   segment_h5 -> file stem without a trailing _<n>
#   pairs      -> file stem without a trailing _(<n>) / _<n>
#

import os
import re
import glob
import time

import h5py
import numpy as np
import pandas as pd

L = 96
STEP_S = 900
_TRAIL = re.compile(r"^(?P<s>.+?)_(\(\d+\)|\d+)$")


def _stem_subject(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = _TRAIL.match(stem)
    return m.group("s") if m else stem


def _files(path, ext):
    fs = glob.glob(os.path.join(path, "**", "*" + ext), recursive=True)
    return sorted(f for f in fs if not os.path.basename(f).startswith("."))


def detect_format(path):
    if _files(path, ".csv"):
        return "csv"
    h = _files(path, ".h5")
    if not h:
        raise RuntimeError(f"no .csv or .h5 files under {path}")
    with h5py.File(h[0], "r") as f:
        return "pairs" if "label" in f else "segment_h5"


def load_segments(path, fmt="auto", subject_map=None, verbose=True):
    """Return list of dict(subject, name, g [float64, NaN=missing], st [int64 unix s])."""
    fmt = detect_format(path) if fmt == "auto" else fmt
    smap = None
    if subject_map:
        m = pd.read_csv(subject_map)
        smap = dict(zip(m.iloc[:, 0].astype(str), m.iloc[:, 1].astype(str)))
    segs = []
    if fmt == "csv":
        files = _files(path, ".csv")
        t0 = time.time()
        for i_f, f in enumerate(files):
            if verbose and i_f and i_f % 500 == 0:
                print(f"  reading {i_f}/{len(files)} files ({time.time() - t0:.0f} s)", flush=True)
            df = pd.read_csv(f)
            g = pd.to_numeric(df["GLU"], errors="coerce").to_numpy(np.float64)
            st = pd.to_numeric(df["TIME STAMP"], errors="coerce").to_numpy(np.float64)
            ok = np.isfinite(st)
            if ok.sum() < 2 * L:
                continue
            g, st = g[ok], st[ok].astype(np.int64)
            sid = str(df["ID"].iloc[0])
            segs.append(dict(subject=smap.get(sid, sid) if smap else sid,
                             name=os.path.splitext(os.path.basename(f))[0], g=g, st=st))
    elif fmt == "segment_h5":
        for f in _files(path, ".h5"):
            with h5py.File(f, "r") as h:
                g = h["data"][()].reshape(-1).astype(np.float64)
                st = h["stamp"][()].reshape(-1).astype(np.int64)
            if len(g) < 2 * L:
                continue
            sid = _stem_subject(f)
            segs.append(dict(subject=smap.get(sid, sid) if smap else sid,
                             name=os.path.splitext(os.path.basename(f))[0], g=g, st=st))
    elif fmt == "pairs":
        days = {}
        for f in _files(path, ".h5"):
            sid = _stem_subject(f)
            with h5py.File(f, "r") as h:
                for k, ks in (("data", "data_stamp"), ("label", "label_stamp")):
                    v = h[k][()].reshape(-1).astype(np.float64)
                    s = h[ks][()].reshape(-1).astype(np.int64)
                    days.setdefault(sid, {})[int(s[0])] = (v, s)
        for sid, d in days.items():
            keys = sorted(d)
            # split into runs of consecutive days
            run = [keys[0]]
            runs = []
            for k in keys[1:]:
                if abs(k - run[-1] - 86400) <= 3600:
                    run.append(k)
                else:
                    runs.append(run); run = [k]
            runs.append(run)
            for r_i, r in enumerate(runs):
                g = np.concatenate([d[k][0] for k in r])
                st = np.concatenate([d[k][1] for k in r])
                if len(g) >= 2 * L:
                    segs.append(dict(subject=smap.get(sid, sid) if smap else sid,
                                     name=f"{sid}_run{r_i}", g=g, st=st))
    else:
        raise ValueError(fmt)
    if verbose:
        n_pts = sum(len(s["g"]) for s in segs)
        print(f"[{fmt}] {path}: {len(segs)} segments, {len({s['subject'] for s in segs})} subjects, "
              f"{n_pts:,} points ({n_pts / 96:,.0f} days)")
    return segs


def time_of_day_features(st):
    """sin/cos of the 15-min slot of the LOCAL clock time (same as utils.build_time_features_from_unix_seconds)."""
    st = np.asarray(st, dtype=np.int64)
    off = np.empty(len(st), dtype=np.int64)
    # local UTC offset, evaluated once per hour of data (handles DST if any)
    for i in range(0, len(st), 4):
        off[i:i + 4] = time.localtime(int(st[i])).tm_gmtoff
    sec = (st + off) % 86400
    slot = (sec // 3600) * 4 + (sec % 3600) // 60 // 15
    a = 2 * np.pi * slot / 96.0
    return np.stack([np.sin(a), np.cos(a)], 1).astype(np.float32)


def valid_origins(g, ctx, horizon=L, stride=1, need_history=None, midnight_only=False, st=None):
    """Indices t such that g[t-need:t+horizon] are all finite (need = max(ctx, need_history))."""
    need = max(ctx, need_history or 0)
    fin = np.isfinite(g).astype(np.int64)
    cs = np.r_[0, np.cumsum(fin)]
    t = np.arange(need, len(g) - horizon + 1)
    ok = (cs[t + horizon] - cs[t - need]) == (need + horizon)
    t = t[ok]
    if midnight_only:
        tf = time_of_day_features(st[t])
        t = t[(np.abs(tf[:, 0]) < 1e-6) & (tf[:, 1] > 0.999)]
    return t[::stride] if stride > 1 else t


def split_subjects(subjects, val_frac=0.1, n_folds=0, fold=0, seed=42, subject_frac=1.0):
    """Subject-level split -> (train, val, test) subject sets. test is empty unless n_folds > 0."""
    subj = np.array(sorted(set(subjects)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(subj)
    test = set()
    if n_folds and n_folds > 1:
        folds = np.array_split(perm, n_folds)
        test = set(folds[fold])
        perm = np.random.default_rng(seed + 1000 + fold).permutation([s for s in perm if s not in test])
    n_val = max(1, int(round(len(perm) * val_frac)))
    val = set(perm[:n_val])
    train = list(perm[n_val:])
    if subject_frac < 1.0:
        train = list(rng.choice(train, max(1, int(round(len(train) * subject_frac))), replace=False))
    return set(train), val, test


def personal_profile(g, n_days=7):
    """For every index i: mean of the same clock slot on the previous n_days days (g[i-96k], k=1..n_days)
    and the fraction of those days that were observed. Uses only data strictly before i, so for a
    forecast issued at t the values at t..t+95 never look at t or later (no leakage)."""
    n = len(g)
    acc = np.zeros(n); cnt = np.zeros(n)
    for k in range(1, n_days + 1):
        sh = np.full(n, np.nan)
        sh[k * L:] = g[:n - k * L] if n > k * L else sh[k * L:]
        ok = np.isfinite(sh)
        acc[ok] += sh[ok]; cnt[ok] += 1
    prof = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return prof, cnt / n_days


# ---------------------------------------------------------------------------------------------
# Long context as hourly patches (GlucoFM-style patch tokens)
LONG_FEATS = 8   # mean, sd, last-first, min, max (normalised), observed fraction, sin, cos (patch start)


def hourly_patch_stats(g, st, mean, std, patch=4):
    """Statistics of the `patch` readings starting at every index i (rolling, so patches can be aligned
    to any forecast origin). Returns float32 [n, LONG_FEATS]; rows that would run past the end are NaN-free
    zeros with observed fraction 0."""
    n = len(g)
    gn = (np.asarray(g, dtype=np.float64) - mean) / std
    pad = np.concatenate([gn, np.full(patch, np.nan)])
    W = np.lib.stride_tricks.sliding_window_view(pad, patch)[:n]             # [n, patch]
    ok = np.isfinite(W)
    cnt = ok.sum(1)
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.where(cnt > 0, np.nanmean(np.where(ok, W, np.nan), 1), 0.0)
        sd = np.where(cnt > 1, np.nanstd(np.where(ok, W, np.nan), 1), 0.0)
        mn = np.where(cnt > 0, np.nanmin(np.where(ok, W, np.inf), 1), 0.0)
        mx = np.where(cnt > 0, np.nanmax(np.where(ok, W, -np.inf), 1), 0.0)
    first = np.where(ok[:, 0], W[:, 0], mu); last = np.where(ok[:, -1], W[:, -1], mu)
    tf = time_of_day_features(st)
    out = np.stack([mu, sd, last - first, mn, mx, cnt / patch, tf[:, 0], tf[:, 1]], 1)
    out[cnt == 0, :6] = 0.0
    return np.nan_to_num(out).astype(np.float32)


def long_context(stats, t, days, patch=4):
    """Patch tokens covering [t - days*96, t): [days*96/patch, LONG_FEATS] plus the day lag (0 = most recent
    day) of each token. Patches before the start of the series get observed fraction 0."""
    n_tok = days * L // patch
    starts = t - days * L + patch * np.arange(n_tok)
    out = np.zeros((n_tok, LONG_FEATS), dtype=np.float32)
    ok = starts >= 0
    out[ok] = stats[starts[ok]]
    lag = (days * L - 1 - patch * np.arange(n_tok)) // L                     # 0..days-1
    return out, lag.astype(np.int64)


# ---------------------------------------------------------------------------------------------
# Meal-timing context (personal, day-type aware). All features of index i use only readings at
# i - 96k (k >= 1) or calendar information, so they never look at the forecast window (no leakage).
MEAL_FEATS = 8   # same-day-type profile, its availability, same weekday last week, its availability,
                 # rise (meal) intensity at this clock time on previous days, day-off flag, dow sin, dow cos
RISE_MGDL = 30.0  # rise within 1 h that counts as a meal-like excursion


def _day_off(st):
    """1 for Saturday, Sunday and Japanese public holidays (local clock of this process), else 0;
    also returns the day of week (0 = Monday)."""
    import datetime
    try:
        import jpholiday
    except ImportError:
        jpholiday = None
    st = np.asarray(st, dtype=np.int64)
    off = np.zeros(len(st), np.float32); dow = np.zeros(len(st), np.int64)
    if len(st) == 0:
        return off, dow
    # local calendar day of every reading (offset evaluated per hour, as in time_of_day_features)
    loc = np.empty(len(st), np.int64)
    for i in range(0, len(st), 4):
        loc[i:i + 4] = st[i] + time.localtime(int(st[i])).tm_gmtoff
    dnum = loc // 86400
    for d in np.unique(dnum):
        dd = datetime.date(1970, 1, 1) + datetime.timedelta(days=int(d))
        sel = dnum == d
        off[sel] = float(dd.weekday() >= 5 or (jpholiday is not None and jpholiday.is_holiday(dd)))
        dow[sel] = dd.weekday()
    return off, dow


def rise_events(g, thr=RISE_MGDL, win=4, refractory=8):
    """Causal detection of meal-like rises: index j where g[j] - min(g[j-win..j-1]) >= thr for the first
    time within `refractory` steps (uses only g up to j). Returns a 0/1 float array."""
    g = np.asarray(g, dtype=np.float64)
    n = len(g); r = np.zeros(n, np.float32)
    if n <= win:
        return r
    mn = np.full(n, np.inf)
    for k in range(1, win + 1):
        sh = np.full(n, np.inf); sh[k:] = np.where(np.isfinite(g[:-k]), g[:-k], np.inf)
        mn = np.minimum(mn, sh)
    with np.errstate(invalid="ignore"):
        cand = np.where(np.isfinite(g) & np.isfinite(mn) & (g - mn >= thr))[0]
    last = -10 ** 9
    for j in cand:
        if j - last > refractory:
            r[j] = 1.0
        last = j if j - last > refractory else last
    return r


def meal_context(g, st, mean, std, n_days=13):
    """[n, MEAL_FEATS] float32 for one segment (see MEAL_FEATS)."""
    g = np.asarray(g, dtype=np.float64); n = len(g)
    off, dow = _day_off(st)
    r = rise_events(g)
    rs = r.copy()                                   # 'a rise was detected within the last hour'
    for k in range(1, 5):
        rs[k:] = np.maximum(rs[k:], r[:-k])
    acc = np.zeros(n); cnt = np.zeros(n)
    racc = np.zeros(n); rw = np.zeros(n)
    for k in range(1, n_days + 1):
        s = k * L
        if s >= n:
            break
        gk = np.full(n, np.nan); gk[s:] = g[:n - s]
        ok_k = np.zeros(n, bool); ok_k[s:] = np.isfinite(g[:n - s])
        same = np.zeros(n, bool); same[s:] = off[:n - s] == off[s:]
        sel = ok_k & same
        acc[sel] += gk[sel]; cnt[sel] += 1
        w = np.where(same, 1.0, 0.25) * (2.0 if k % 7 == 0 else 1.0)
        rk = np.zeros(n); rk[s:] = rs[:n - s]
        racc[ok_k] += (w * rk)[ok_k]; rw[ok_k] += w[ok_k]
    out = np.zeros((n, MEAL_FEATS), np.float32)
    out[:, 0] = np.where(cnt > 0, (acc / np.maximum(cnt, 1) - mean) / std, 0.0)
    out[:, 1] = np.minimum(cnt / 7.0, 1.0)
    l7 = np.full(n, np.nan)
    if n > 7 * L:
        l7[7 * L:] = g[:n - 7 * L]
    out[:, 2] = np.where(np.isfinite(l7), (l7 - mean) / std, 0.0)
    out[:, 3] = np.isfinite(l7).astype(np.float32)
    out[:, 4] = np.where(rw > 0, racc / np.maximum(rw, 1e-9), 0.0)
    out[:, 5] = off
    out[:, 6] = np.sin(2 * np.pi * dow / 7); out[:, 7] = np.cos(2 * np.pi * dow / 7)
    return out


def onset_match(S, Y, tol=2, thr=RISE_MGDL):
    """Peak-timing metrics on mg/dL arrays. S [N, M, 96] sampled trajectories, Y [N, 96] observed.
    hit rate  : share of observed rises that a sampled trajectory reproduces within +/- tol steps
                (averaged over samples)
    precision : share of sampled rises that match an observed rise within +/- tol steps
    rises per day in observed and sampled days."""
    hits = obs = pred = prec = 0.0
    for i in range(len(Y)):
        ro = np.where(rise_events(Y[i], thr) > 0)[0]
        for m in range(S.shape[1]):
            rp = np.where(rise_events(S[i, m], thr) > 0)[0]
            obs += len(ro); pred += len(rp)
            if len(ro) and len(rp):
                dmat = np.abs(ro[:, None] - rp[None, :])
                hits += (dmat.min(1) <= tol).sum(); prec += (dmat.min(0) <= tol).sum()
    M = S.shape[1]
    return dict(rise_hit_rate=hits / max(obs, 1), rise_precision=prec / max(pred, 1),
                rises_per_day_obs=obs / M / max(len(Y), 1), rises_per_day_gen=pred / M / max(len(Y), 1))


# ---------------------------------------------------------------------------------------------
# Personal excursion memory: every meal-like rise of the previous days becomes one token describing
# when it happened and how glucose rose and fell. Only excursions whose 4-h post-peak window ended
# before the forecast origin are used (no leakage).
EXC_FEATS = 36    # days ago, same day type as forecast day, sin/cos of peak time, day-off, height, rise time,
                  # time to fall halfway, fall observed, undershoot, baseline, 25-point shape (-2 h .. +4 h)
EXC_MAX = 40      # most recent excursions kept
EXC_DAYS = 13     # look-back in days


def excursion_table(g, st, mean, std):
    """Per segment: peak index, end index (peak + 4 h), day-off flag and static features of every
    excursion (the first two token features, which depend on the forecast origin, are left 0)."""
    g = np.asarray(g, dtype=np.float64); n = len(g)
    off, _ = _day_off(st)
    tf = time_of_day_features(st)
    P, E, OFF, FE = [], [], [], []
    for j in np.where(rise_events(g) > 0)[0]:
        a = max(0, j - 4); o = a + int(np.nanargmin(g[a:j + 1]))
        if j + 12 >= n:
            continue
        p = j + int(np.nanargmax(g[j:j + 13]))
        if p + 16 >= n or not np.isfinite(g[p:p + 17]).all():
            continue
        h = g[p] - g[o]
        after = g[p:p + 17]
        idx = np.where(after <= g[o] + h / 2)[0]
        lo = max(0, p - 8)
        tmpl = np.full(25, np.nan); tmpl[8 - (p - lo):] = g[lo:p + 17]
        tmpl = np.where(np.isfinite(tmpl), (tmpl - g[o]) / std, 0.0)
        f = np.zeros(EXC_FEATS, np.float32)
        f[2:4] = tf[p]; f[4] = off[p]
        f[5] = h / std; f[6] = (p - o) * 15 / 180.0
        f[7] = (idx[0] * 15 / 240.0) if len(idx) else 1.0; f[8] = float(len(idx) > 0)
        f[9] = (g[o] - np.nanmin(after)) / std; f[10] = (g[o] - mean) / std
        f[11:] = tmpl
        P.append(p); E.append(p + 16); OFF.append(off[p]); FE.append(f)
    return {"peak": np.array(P, np.int64), "end": np.array(E, np.int64), "off": np.array(OFF, np.float32),
            "feat": np.stack(FE) if FE else np.zeros((0, EXC_FEATS), np.float32), "day_off": off}


def excursion_tokens(tab, t):
    """Tokens [EXC_MAX, EXC_FEATS] and padding mask [EXC_MAX] (True = empty) for a forecast issued at t."""
    tok = np.zeros((EXC_MAX, EXC_FEATS), np.float32); pad = np.ones(EXC_MAX, bool)
    sel = np.where((tab["end"] < t) & (tab["peak"] >= t - EXC_DAYS * L))[0][-EXC_MAX:]
    if len(sel):
        off_t = tab["day_off"][min(t, len(tab["day_off"]) - 1)]
        f = tab["feat"][sel].copy()
        f[:, 0] = (t - tab["peak"][sel]) / (L * EXC_DAYS)
        f[:, 1] = (tab["off"][sel] == off_t).astype(np.float32)
        tok[:len(sel)] = f; pad[:len(sel)] = False
    return tok, pad


def excursion_kinetics(g, thr=RISE_MGDL):
    """Rise/fall characteristics of every meal-like rise in a series (mg/dL):
    rows of (height, rise time [min], time to fall halfway back [min, NaN if not within 4 h], rise rate)."""
    g = np.asarray(g, dtype=np.float64); out = []
    for j in np.where(rise_events(g, thr) > 0)[0]:
        a = max(0, j - 4); o = a + int(np.nanargmin(g[a:j + 1])); e = min(len(g), j + 13)
        if e - j < 4:
            continue
        p = j + int(np.nanargmax(g[j:e])); h = g[p] - g[o]
        after = g[p:min(len(g), p + 17)]; idx = np.where(after <= g[o] + h / 2)[0]
        out.append((h, (p - o) * 15.0, idx[0] * 15.0 if len(idx) else np.nan, h / max(p - o, 1)))
    return out
