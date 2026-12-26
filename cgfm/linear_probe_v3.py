#
# Readout study (A1-A3): linear probe on patient-level features built from feature_v3 day files.
# Same probe as ablation_summary.linear_probe (StandardScaler + L2 logistic regression C=0.1, balanced,
# repeated stratified 5-fold x 10, random_state 0), so "fine:mean" reproduces AUROC_lin_* there.
#
# Variants: <key[+key]>:<aggregation over the days of a patient>
#   keys  fine | all | gen | obs          (see extract_features_v3.py)
#   agg   mean | ms (mean, SD) | mm (mean, max) | msm (mean, SD, max)
#
#   python linear_probe_v3.py --runs Full Full_s2 Full_s3 mJEPA mJEPA_s2 mJEPA_s3 --out ./readout_v3
#
import os
import glob
import argparse

import h5py
import numpy as np
import pandas as pd

from ablation_summary import TASKS, get_label, get_patient_id

VARIANTS = ["fine:mean", "fine:ms", "fine:mm", "fine:msm", "all:mean", "all:ms",
            "gen:mean", "gen:ms", "obs:mean", "obs:ms",
            "fine+gen:mean", "fine+gen:ms", "fine+obs:mean", "fine+obs:ms", "fine+gen+obs:ms"]


def load(feature_dir, ds, task):
    by_p = {}
    for p in sorted(glob.glob(os.path.join(feature_dir, "*.h5"))):
        by_p.setdefault(get_patient_id(p, ds), []).append(p)
    pats, y = [], []
    for pid, fs in by_p.items():
        d = {}
        for f in fs:
            with h5py.File(f, "r") as h:
                for k in h:
                    d.setdefault(k, []).append(np.asarray(h[k][()]).reshape(-1))
        pats.append({k: np.stack(v) for k, v in d.items()})
        y.append(get_label(fs[0], task))
    return pats, np.array(y)


def agg(D, how):
    parts = [D.mean(0)]
    if how in ("ms", "msm"):
        parts.append(D.std(0))
    if how in ("mm", "msm"):
        parts.append(D.max(0))
    return np.concatenate(parts)


def probe(X, y, n_rep=10):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    au, ap = [], []
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=0).split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        s = clf.predict_proba(X[te])[:, 1]
        au.append(roc_auc_score(y[te], s)); ap.append(average_precision_score(y[te], s))
    return float(np.mean(au)), float(np.mean(ap))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--root", default="./feature_v3")
    ap.add_argument("--out", default="./readout_v3")
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        for ds, task in TASKS:
            pats, y = load(os.path.join(a.root, run, ds), ds, task)
            for v in VARIANTS:
                keys, how = v.split(":")
                X = np.stack([np.concatenate([agg(P[k], how) for k in keys.split("+")]) for P in pats])
                X = X[:, X.std(0) > 0]                   # drop constant columns (e.g. SD over 1 day)
                au, pr = probe(X, y)
                rows.append(dict(run=run, group=run.split("_s")[0], task=f"{ds}_{task}", variant=v,
                                 n_patients=len(y), n_pos=int(y.sum()), dim=X.shape[1], AUROC=au, PRAUC=pr))
            print(f"  {run} {ds}_{task} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out + "_per_run.csv", index=False)
    g = df.groupby(["group", "variant", "task"])[["AUROC", "PRAUC"]].agg(["mean", "std"]).reset_index()
    g.columns = ["_".join(c).strip("_") for c in g.columns]
    g.to_csv(a.out + ".csv", index=False)
    for metric in ("AUROC", "PRAUC"):
        t = df.groupby(["group", "variant", "task"])[metric].mean().unstack("task")
        t["avg"] = t.mean(1)
        print(f"\n=== {metric} (mean over seeds)\n" + t.round(3).to_string())


if __name__ == "__main__":
    main()
