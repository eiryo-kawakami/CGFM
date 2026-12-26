#
# One table for the ablation study: every run in rows, the key numbers in columns.
# Replicates named <run>_s<k> (other seeds) are pooled with <run> and shown as mean +/- SD.
#
#   python ablation_summary.py --runs Full Base mAmp mProf mLong mSE mGen mAug mJEPA FullMid Full10 Full30 \
#          CGMscratch CGMft --out ./ablation_summary
#
# Columns (all optional -- missing inputs are left empty)
#   training      best epoch, validation SD ratio at the selected epoch      exp/v2_<run>/history.csv
#   CGMacros      MAE at 30 min / 1 h / 2 h / 4 h, mean MAE over 24 h,       eval_v2_CGMacros/
#                 longest horizon significantly better than the best baseline
#   PHAGE test    same                                                       eval_v2_PHAGEtest/
#   next day      within-person r of the daily mean; between-person r of     .../nextday_metrics/
#                 daily SD and CV (from sampled trajectories if the model is generative)
#   classification AUROC of classification.py (5-fold, mean)                result_v2/<run>/...
#                 + linear probe (logistic regression on patient-mean features, repeated
#                 stratified 5-fold x 10; AUROC and PR-AUC) -- lower variance than the MLP head
#
import os
import glob
import argparse
import re

import numpy as np
import pandas as pd

TASKS = [("shanghai", "1vs2"), ("shanghai", "mic"), ("shanghai", "mac"), ("colas", "t2d")]


def base_name(run):
    return re.sub(r"_s\d+$", "", run)


def training_cols(run):
    p = f"./exp/v2_{run}/history.csv"
    if not os.path.exists(p):
        return {}
    h = pd.read_csv(p)
    h = h[pd.to_numeric(h["epoch"], errors="coerce").notna()]
    b = h.loc[h["val_loss"].idxmin()]
    out = {"best_epoch": int(b["epoch"]), "epochs_run": int(h["epoch"].max())}
    if "val_sd_ratio" in h:
        out["val_SD_ratio"] = float(b["val_sd_ratio"])
    return out


def forecast_cols(eval_dir, name, tag):
    out = {}
    p = os.path.join(eval_dir, "horizon_curve.csv")
    if os.path.exists(p):
        h = pd.read_csv(p)
        h = h[h.method == name]
        if len(h):
            for m in (30, 60, 120, 240):
                v = h[h.horizon_min == m].mae
                if len(v):
                    out[f"{tag}_MAE_{m}m"] = float(v.iloc[0])
            out[f"{tag}_MAE_24h_mean"] = float(h.mae.mean())
    p = os.path.join(eval_dir, "crossover_summary.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        c = c[c.model == name]
        if len(c):
            out[f"{tag}_longest_sig_better_min"] = c.longest_sig_better_min.iloc[0]
    p = os.path.join(eval_dir, "nextday_metrics", "nextday_metrics_summary.csv")
    if os.path.exists(p):
        t = pd.read_csv(p)
        methods = set(t.method)
        gen = name + "_gen" if name + "_gen" in methods else name
        def get(metric, method, q):
            v = t[(t.metric == metric) & (t.method == method)][q]
            return float(v.iloc[0]) if len(v) else np.nan
        if name in methods:
            out[f"{tag}_nextday_mean_r_within"] = get("Mean glucose", name, "r_within")
            out[f"{tag}_nextday_mean_r_between"] = get("Mean glucose", name, "r_between")
            out[f"{tag}_nextday_TIR_r_between"] = get("TIR 70-180", name, "r_between")
            out[f"{tag}_nextday_SD_r_between"] = get("SD", gen, "r_between")
            out[f"{tag}_nextday_CV_r_between"] = get("CV", gen, "r_between")
            out[f"{tag}_nextday_SD_r_within"] = get("SD", gen, "r_within")
    return out


def cls_cols(run, root):
    out = {}
    for ds, task in TASKS:
        f = glob.glob(os.path.join(root, run, f"classification_{ds}_{task}", "result", "*_5fold_mean_sd.csv"))
        if f:
            t = pd.read_csv(f[0]).set_index("Metric")
            out[f"AUROC_mlp_{ds}_{task}"] = float(t.loc["Test AUC", "Mean"]) / 100.0
    return out


def get_label(path, task):
    """Same label parsing as classification.py."""
    parts = os.path.splitext(os.path.basename(path))[0].split("_")
    pos = {"1vs2": -4, "com": -3, "mac": -2, "mic": -1, "t2d": -2}[task]
    mapping = {"FALSE": 0, "TRUE": 1} if task == "t2d" else {"0": 0, "1": 1}
    return mapping[parts[pos]]


def get_patient_id(path, ds):
    return os.path.basename(path).split("_")[0]


def linear_probe(feature_dir, ds, task, n_rep=10):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    import h5py
    files = sorted(glob.glob(os.path.join(feature_dir, "*.h5")))
    if not files:
        return {}
    by_p = {}
    for p in files:
        by_p.setdefault(get_patient_id(p, ds), []).append(p)
    X, y = [], []
    for pid, fs in by_p.items():
        X.append(np.mean([np.asarray(h5py.File(f, "r")["feature"][()]).reshape(-1) for f in fs], 0))
        y.append(get_label(fs[0], task))
    X, y = np.array(X), np.array(y)
    if min(np.bincount(y)) < 5:
        return {}
    au, ap = [], []
    for r, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=0).split(X, y)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        s = clf.predict_proba(X[te])[:, 1]
        au.append(roc_auc_score(y[te], s)); ap.append(average_precision_score(y[te], s))
    return {f"AUROC_lin_{ds}_{task}": float(np.mean(au)), f"PRAUC_lin_{ds}_{task}": float(np.mean(ap))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run names (exp/v2_<run>); seeds as <run>_s2 ...")
    ap.add_argument("--cgm_eval", default="./eval_v2_CGMacros")
    ap.add_argument("--phage_eval", default="./eval_v2_PHAGEtest")
    ap.add_argument("--cls_root", default="./result_v2")
    ap.add_argument("--feature_root", default="./feature_v2")
    ap.add_argument("--out", default="./ablation_summary")
    a = ap.parse_args()

    rows = []
    for run in a.runs:
        r = {"run": run, "group": base_name(run)}
        r.update(training_cols(run))
        r.update(forecast_cols(a.cgm_eval, run, "CGMacros"))
        r.update(forecast_cols(a.phage_eval, run, "PHAGE"))
        r.update(cls_cols(run, a.cls_root))
        for ds, task in TASKS:
            r.update(linear_probe(os.path.join(a.feature_root, run, ds), ds, task))
        rows.append(r)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(a.out + "_per_run.csv", index=False)

    num = per_run.drop(columns=["run"]).groupby("group", sort=False)
    mean, sd, n = num.mean(numeric_only=True), num.std(numeric_only=True), num.size()
    fmt = mean.copy().astype(object)
    for c in mean.columns:
        for g in mean.index:
            m, s = mean.loc[g, c], sd.loc[g, c]
            fmt.loc[g, c] = "" if pd.isna(m) else (f"{m:.3f}" if n[g] == 1 or pd.isna(s) else f"{m:.3f} ± {s:.3f}")
    fmt.insert(0, "n_seeds", n)
    fmt.to_csv(a.out + ".csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(fmt.T.to_string())
    print("\nsaved", a.out + ".csv and", a.out + "_per_run.csv")


if __name__ == "__main__":
    main()
