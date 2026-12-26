#
# Classification numbers for fig_classification (no model is run; features already extracted).
#
# (1) Linear probe, re-run exactly as linear_probe_v3.py (StandardScaler + L2 logistic regression C=0.1,
#     balanced, RepeatedStratifiedKFold 5 x 10, random_state 0) on feature_v3/<run>, but this time the
#     out-of-fold (OOF) scores are kept so that patient-bootstrap CIs and paired tests can be computed.
#       point estimate  = mean over the 50 folds (identical to readout_v3.csv), mean over seeds
#       95% CI / p      = 2000 patient bootstrap resamples (stratified by class) of the pooled-OOF AUROC,
#                         averaged over the 10 repeats and the seeds; CI is reported as the fold-mean
#                         point estimate +/- the bootstrap percentile offsets of the pooled AUROC.
#       paired p        = two-sided bootstrap p of (variant - obs:mean), same resamples.
# (2) MLP protocol (classification.py, one 5-fold split with seed 3333, identical split for all models):
#     CGFM (result_v2/mJEPA*), Base, Full and CGMformer (result_repeat = published CGMformer weights,
#     features ../4_CGMFormer_Repeat/feature) -> fold-mean AUROC, plus pooled-OOF AUROC with patient
#     bootstrap CI and paired bootstrap CGFM vs CGMformer (same patients, same folds).
#
#   python paper_cell/compute_classification.py
#
import os
import sys
import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from linear_probe_v3 import load, agg  # noqa: E402

TAB = "./paper_cell/tables"
CACHE = "./paper_cell/cache"
TASKS = [("shanghai", "1vs2"), ("shanghai", "mic"), ("shanghai", "mac"), ("colas", "t2d")]
RUNS = {"CGFM": ["mJEPA_hn", "mJEPA_s2_hn", "mJEPA_s3_hn"]}   # _hn: gen features with hourly-correlated noise (fine/obs identical)
VARIANTS = ["fine:mean", "obs:mean", "gen:mean", "fine+obs:mean"]
NB = 2000


def auc_weighted(s, y, W):
    """AUROC for each row of bootstrap count matrix W [B, n] (ties counted 1/2)."""
    o = np.argsort(s, kind="mergesort")
    s, y, W = s[o], y[o], W[:, o]
    # group ties
    _, start = np.unique(s, return_index=True)
    grp = np.zeros(len(s), int); grp[start[1:]] = 1; grp = np.cumsum(grp)
    G = grp.max() + 1
    Wp = np.zeros((W.shape[0], G)); Wn = np.zeros((W.shape[0], G))
    for g_, yy, col in zip(grp, y, W.T):
        if yy == 1: Wp[:, g_] += col
        else: Wn[:, g_] += col
    neg_before = np.cumsum(Wn, 1) - Wn
    num = (Wp * (neg_before + 0.5 * Wn)).sum(1)
    return num / (Wp.sum(1) * Wn.sum(1))


def probe_oof(X, y, n_rep=10):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import roc_auc_score
    oof = np.zeros((n_rep, len(y))); au = []
    for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=0).split(X, y)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        s = clf.predict_proba(X[te])[:, 1]
        oof[i // 5, te] = s
        au.append(roc_auc_score(y[te], s))
    return oof, float(np.mean(au))


def boot_W(y, rng):
    idx_p, idx_n = np.where(y == 1)[0], np.where(y == 0)[0]
    W = np.zeros((NB, len(y)))
    for b in range(NB):
        for idx in (idx_p, idx_n):
            np.add.at(W[b], rng.choice(idx, len(idx), replace=True), 1)
    return W


def linear_part():
    cache = os.path.join(CACHE, "probe_oof.npz")
    if os.path.exists(cache):
        Z = dict(np.load(cache, allow_pickle=True))
    else:
        Z = {}
        for ds, task in TASKS:
            for run in RUNS["CGFM"]:
                pats, y = load(os.path.join("./feature_v3", run, ds), ds, task)
                Z[f"y|{ds}_{task}"] = y
                for v in VARIANTS:
                    keys, how = v.split(":")
                    X = np.stack([np.concatenate([agg(P[k], how) for k in keys.split("+")]) for P in pats])
                    X = X[:, X.std(0) > 0]
                    oof, fm = probe_oof(X, y)
                    Z[f"oof|{ds}_{task}|{run}|{v}"] = oof
                    Z[f"fm|{ds}_{task}|{run}|{v}"] = np.array(fm)
                print(f"  probe {run} {ds}_{task}", flush=True)
        np.savez(cache, **Z)
    rows, rng = [], np.random.default_rng(0)
    for ds, task in TASKS:
        t = f"{ds}_{task}"
        y = Z[f"y|{t}"]
        W = boot_W(y, rng)
        bt, pt, fm = {}, {}, {}
        for v in VARIANTS:
            runs = RUNS["CGFM"]
            fm[v] = [float(Z[f"fm|{t}|{r}|{v}"]) for r in runs]
            per = [auc_weighted(Z[f"oof|{t}|{r}|{v}"][i], y, W) for r in runs for i in range(10)]
            bt[v] = np.mean(per, 0)
            pt[v] = np.mean([auc_weighted(Z[f"oof|{t}|{r}|{v}"][i], y, np.ones((1, len(y))))[0]
                             for r in runs for i in range(10)])
        for v in VARIANTS:
            m = np.mean(fm[v])
            lo, hi = np.percentile(bt[v], [2.5, 97.5])
            d = bt[v] - bt["obs:mean"]
            dpt = pt[v] - pt["obs:mean"]
            p = 1.0 if v == "obs:mean" else min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            rows.append(dict(task=t, n=len(y), n_pos=int(y.sum()), variant=v, auroc_foldmean=m,
                             seed_sd=np.std(fm[v], ddof=1) if v != "obs:mean" else 0.0,
                             seed1=fm[v][0], seed2=fm[v][1], seed3=fm[v][2],
                             auroc_pooled=pt[v], ci_lo=m + (lo - pt[v]), ci_hi=m + (hi - pt[v]),
                             diff_vs_obs_pooled=dpt, diff_ci_lo=np.percentile(d, 2.5),
                             diff_ci_hi=np.percentile(d, 97.5), p_vs_obs=p))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, "cls_linear_probe_ci.csv"), index=False)
    print(df.round(3).to_string())


def mlp_read(d, ds, task):
    base = f"{d}/classification_{ds}_{task}/result/FeaturePatientMean_{ds}_{task}"
    if not os.path.exists(base + "_5fold_mean_sd.csv"):
        return None
    t = pd.read_csv(base + "_5fold_mean_sd.csv").set_index("Metric")
    ys, ss, fold = [], [], []
    for k in range(5):
        z = np.load(f"{base}_fold{k}_test_outputs.npz")
        o = z["outputs"]; e = np.exp(o - o.max(1, keepdims=True)); p = e[:, 1] / e.sum(1)
        ys.append(z["targets"]); ss.append(p); fold.append(np.full(len(p), k))
    return dict(fold_mean=t.loc["Test AUC", "Mean"] / 100, fold_sd=t.loc["Test AUC", "SD"] / 100,
                y=np.concatenate(ys), s=np.concatenate(ss), fold=np.concatenate(fold))


def mlp_part():
    models = {"CGFM": ["result_v2/mJEPA", "result_v2/mJEPA_s2", "result_v2/mJEPA_s3"],
              "Full (+JEPA)": ["result_v2/Full", "result_v2/Full_s2", "result_v2/Full_s3"],
              "Base": ["result_v2/Base", "result_v2/Base_s2", "result_v2/Base_s3"],
              "CGMformer": ["result_repeat"]}
    rows, rng = [], np.random.default_rng(1)
    for ds, task in TASKS:
        R = {m: [mlp_read(d, ds, task) for d in ds_] for m, ds_ in models.items()}
        y = R["CGMformer"][0]["y"]
        for m in R:
            for r in R[m]:
                if not np.array_equal(r["y"], y):
                    raise RuntimeError(f"label order differs for {m} {ds}_{task}: splits not identical")
        W = boot_W(y, rng)
        bt = {m: np.mean([auc_weighted(r["s"], y, W) for r in R[m]], 0) for m in R}
        for m in R:
            fmv = [r["fold_mean"] for r in R[m]]
            pt = np.mean([auc_weighted(r["s"], y, np.ones((1, len(y))))[0] for r in R[m]])
            lo, hi = np.percentile(bt[m], [2.5, 97.5])
            d = bt["CGFM"] - bt[m]
            rows.append(dict(task=f"{ds}_{task}", model=m, n_seeds=len(fmv), auroc_foldmean=np.mean(fmv),
                             seed_sd=np.std(fmv, ddof=1) if len(fmv) > 1 else np.nan,
                             fold_sd=np.mean([r["fold_sd"] for r in R[m]]),
                             auroc_pooled=pt, pooled_ci_lo=lo, pooled_ci_hi=hi,
                             phage_minus_model_pooled=float(np.mean(bt["CGFM"]) - np.mean(bt[m])),
                             p_phage_vs_model=np.nan if m == "CGFM" else
                             min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, "cls_mlp_protocol.csv"), index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    linear_part()
    mlp_part()
