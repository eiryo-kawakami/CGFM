# Stratified forecast error by glycaemic status (no model is run).
#  (a) person level: GMI from each person's own CGM (3.31 + 0.02392 * mean glucose), cut at 5.7 / 6.5 %
#      (same cut-offs as HbA1c for prediabetes / diabetes; CGMacros HbA1c labels are not on disk)
#  (b) origin level: glucose at the forecast origin (<70, 70-180, 180-250, >=250 mg/dL)
# Methods: CGFM (mJEPA 3-seed mean), Chronos-2, TimesFM-2.5, AR(8), Ridge, CGFM-levelnorm (mLN 3-seed),
#          primary ensemble. Extra variants can be added with --extra name=path.npz:key[,key...]
#   python stratify_glycemia.py --out ./stratified_glycemia
import argparse, os
import numpy as np, pandas as pd
from cgm_series import load_segments

DS = {"Japan-Fukui test": ("./eval_v2_PHAGEtest", "../1_Dataset_Foundation_Fukui/dataset_6_Add"),
      "CGMacros": ("./eval_v2_CGMacros", "../7_Dataset_Prediction_CGMacros/dataset_v2")}
WIN = {"all_h": np.arange(96), "0-1h": np.arange(4), "2-4h": np.arange(7, 16), "12-24h": np.arange(47, 96)}
GMI_BINS = [(-1, 5.7, "GMI<5.7"), (5.7, 6.5, "GMI 5.7-6.4"), (6.5, 99, "GMI>=6.5")]
ORG_BINS = [(0, 70, "<70"), (70, 180, "70-180"), (180, 250, "180-250"), (250, 999, ">=250")]


def gmi_table(path):
    segs = load_segments(path, verbose=False)
    rows = {}
    for s in segs:
        g = s["g"][np.isfinite(s["g"])]
        r = rows.setdefault(s["subject"], [0.0, 0, 0])
        r[0] += g.sum(); r[1] += len(g); r[2] += (g > 180).sum()
    t = pd.DataFrame([(k, v[0] / v[1], v[2] / v[1]) for k, v in rows.items()], columns=["subject", "mean_glu", "tar180"])
    t["gmi"] = 3.31 + 0.02392 * t.mean_glu
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./stratified_glycemia")
    ap.add_argument("--extra", nargs="*", default=[], help="name=relpath.npz:key1,key2 (relative to eval_dir)")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, drows, prow = [], [], []
    rng = np.random.default_rng(0)
    for ds, (ev, dp) in DS.items():
        o = pd.read_csv(f"{ev}/origins.csv")
        F = np.load(f"{ev}/forecasts.npz"); T = np.load(f"{ev}/tsfm/forecasts_tsfm.npz")
        y = F["y"].astype(np.float32)
        P = {"CGFM": np.mean([F[k] for k in ("mJEPA", "mJEPA_s2", "mJEPA_s3")], 0),
             "Chronos-2": T["chronos2_672"], "TimesFM-2.5": T["timesfm25_672"], "AR(8)": F["ar"],
             "Ridge": np.load(f"{ev}/tsfm/forecasts_simple.npz")["ridgeP"]}
        L = np.load(f"{ev}/levelnorm/forecasts_new.npz")
        P["CGFM-levelnorm"] = np.mean([L[k] for k in ("mLN", "mLN_s2", "mLN_s3")], 0)
        P["CGFM seed1"] = F["mJEPA"]
        P["Ensemble (primary)"] = np.load("./paper_ensemble/forecasts_ensemble.npz")[f"{ds}/primary"]
        for e in a.extra:
            name, spec = e.split("=", 1); f, keys = spec.split(":")
            Z = np.load(os.path.join(ev, f)); P[name] = np.mean([Z[k] for k in keys.split(",")], 0)
        gt = gmi_table(dp)
        gt = gt[gt.subject.isin(set(o.subject.astype(str)))]
        gt.to_csv(f"{a.out}/person_gmi_{ds.replace(' ', '_')}.csv", index=False)
        g_of = dict(zip(gt.subject, gt.gmi))
        o["gmi"] = o.subject.astype(str).map(g_of)
        AE = {m: np.abs(p.astype(np.float32) - y) for m, p in P.items()}
        subj = o.subject.astype(str).values
        strata = [("person", lab, (o.gmi >= lo) & (o.gmi < hi)) for lo, hi, lab in GMI_BINS] + \
                 [("origin", lab, (o.last_glucose >= lo) & (o.last_glucose < hi)) for lo, hi, lab in ORG_BINS] + \
                 [("all", "all", np.ones(len(o), bool))]
        for kind, lab, msk in strata:
            msk = np.asarray(msk)
            if msk.sum() == 0:
                continue
            n_p = len(set(subj[msk]))
            for m, ae in AE.items():
                r = dict(dataset=ds, kind=kind, stratum=lab, n_persons=n_p, n_origins=int(msk.sum()), method=m)
                for w, ix in WIN.items():
                    r[f"mae_{w}"] = ae[msk][:, ix].mean()
                r["mard_all_h"] = (ae[msk] / y[msk]).mean() * 100
                rows.append(r)
            # subject-bootstrap CI of CGFM minus comparator (all horizons), within stratum
            us, codes = np.unique(subj[msk], return_inverse=True)
            n_s = np.bincount(codes).astype(float)
            sums = {m: np.bincount(codes, weights=AE[m][msk].mean(1)) for m in AE}
            Wb = np.stack([np.bincount(rng.integers(0, len(us), len(us)), minlength=len(us)) for _ in range(a.n_boot)])
            for m in AE:
                if m == "CGFM":
                    continue
                d = (sums["CGFM"] - sums[m])
                pt = d.sum() / n_s.sum(); bs = (Wb @ d) / (Wb @ n_s)
                drows.append(dict(dataset=ds, kind=kind, stratum=lab, n_persons=n_p, vs=m, cgfm_minus=pt,
                                  lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
        print(ds, "persons by GMI:", pd.cut(gt.gmi, [-1, 5.7, 6.5, 99], right=False).value_counts().sort_index().to_dict())
    R = pd.DataFrame(rows); D = pd.DataFrame(drows)
    R.to_csv(f"{a.out}/stratified_mae.csv", index=False); D.to_csv(f"{a.out}/stratified_cgfm_diff.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    piv = R.pivot_table(index=["dataset", "kind", "stratum", "n_persons"], columns="method", values="mae_all_h", sort=False)
    print(piv.round(2).to_string())
    print(D.pivot_table(index=["dataset", "kind", "stratum"], columns="vs", values="cgfm_minus", sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
