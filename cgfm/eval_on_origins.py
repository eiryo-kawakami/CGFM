#
# Forecast with new checkpoints on the EXACT origins of an existing evaluate_horizon_curve.py output
# directory and compare with what is stored there (PHAGE-FM runs, baselines, zero-shot TSFMs in ./tsfm).
#
#   TZ=Asia/Tokyo python eval_on_origins.py --eval_dir ./eval_v2_CGMacros \
#       --sample_path ../7_Dataset_Prediction_CGMacros/dataset_v2 --model mLN=./exp/v2_mLN/best_model.pth
#
import os, argparse
import numpy as np, pandas as pd, torch
from cgm_series import load_segments, time_of_day_features
from evaluate_horizon_curve import load_ckpt, fc_model, subject_sums, boot

H = {"15m": 0, "30m": 1, "1h": 3, "2h": 7, "4h": 15, "8h": 31, "12h": 47, "24h": 95}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True); ap.add_argument("--sample_path", required=True)
    ap.add_argument("--model", action="append", default=[], help="NAME=PATH")
    ap.add_argument("--ref", nargs="+", default=["mJEPA", "chronos2_672", "timesfm25_672"])
    ap.add_argument("--n_samples", type=int, default=32); ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(a.eval_dir, "levelnorm"); os.makedirs(out, exist_ok=True)
    o = pd.read_csv(os.path.join(a.eval_dir, "origins.csv")); subj = o.subject.values
    Z = dict(np.load(os.path.join(a.eval_dir, "forecasts.npz"))); Y = Z.pop("y")
    tp = os.path.join(a.eval_dir, "tsfm", "forecasts_tsfm.npz")
    if os.path.exists(tp):
        Z.update(dict(np.load(tp)))
    cache = os.path.join(out, "forecasts_new.npz")
    N = dict(np.load(cache)) if os.path.exists(cache) else {}
    if a.model:
        segs = load_segments(a.sample_path, "auto", None)
        for s in segs:
            s["tf"] = time_of_day_features(s["st"])
        by = {s["name"]: k for k, s in enumerate(segs)}
        org = [(by[n], int(t)) for n, t in zip(o.segment, o.origin_index)]
        for spec in a.model:
            n, p = spec.split("=", 1)
            M = load_ckpt(p, "cuda")
            if M["train"] & set(subj):
                print(f"  WARNING: {n} trained on {len(M['train'] & set(subj))} evaluation subjects")
            N[n], _ = fc_model(M, segs, org, "cuda", n_samples=a.n_samples)
            np.savez_compressed(cache, **N)
    new = list(N)
    seeds = {}
    for base in {n.split("_s")[0] for n in new}:
        ks = [k for k in (base, base + "_s2", base + "_s3") if k in N]
        if len(ks) > 1:
            N[base + "_3seed"] = np.mean([N[k] for k in ks], 0); new.append(base + "_3seed")
    if all(k in Z for k in ("mJEPA", "mJEPA_s2", "mJEPA_s3")):
        Z["mJEPA_3seed"] = np.mean([Z[k] for k in ("mJEPA", "mJEPA_s2", "mJEPA_s3")], 0)
    refs = [r for r in a.ref + ["mJEPA_3seed"] if r in Z]
    rng = np.random.default_rng(0)
    tab = {m: {h: np.abs(P - Y)[:, i].mean() for h, i in H.items()} for m, P in
           [(k, N[k]) for k in new] + [(r, Z[r]) for r in refs] + [(b, Z[b]) for b in ("profile", "ar")]}
    pd.set_option("display.width", 250)
    print("\n== MAE (mg/dL) ==\n" + pd.DataFrame(tab).T.round(2).to_string())
    rows = []
    for m in new:
        for r in refs:
            if m.endswith("_3seed") != r.endswith("_3seed") and not r.startswith(("chronos", "timesfm")):
                continue
            S, n = subject_sums(np.abs(N[m] - Y) - np.abs(Z[r] - Y), subj)
            lo, hi, _ = boot(S, n, rng, a.n_boot)
            D = (np.abs(N[m] - Y) - np.abs(Z[r] - Y)).mean(0)
            rows.append(dict(model=m, ref=r, **{h: f"{D[i]:+.2f}" + ("*" if hi[i] < 0 else "+" if lo[i] > 0 else "")
                                                 for h, i in H.items()}))
    print("\n== new - ref (negative = new better; * CI<0, + CI>0) ==\n" + pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(os.path.join(out, "new_vs_ref.csv"), index=False)
    # bias by subject level (the CGMacros failure mode)
    lvl = pd.Series(Y.mean(1)).groupby(subj).transform("mean").values
    g = pd.cut(lvl, [0, 100, 115, 140, 1000])
    rows = []
    for m, P in [(k, N[k]) for k in new] + [(r, Z[r]) for r in refs]:
        e = (P - Y)[:, 48:].mean(1); ae = np.abs(P - Y)[:, 48:].mean(1)
        rows.append(dict(model=m, **{f"bias{c}": e[g == c].mean() for c in g.categories},
                         **{f"MAE12-24h{c}": ae[g == c].mean() for c in g.categories}))
    print("\n== 12-24h signed error / MAE by subject mean glucose ==\n" + pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
