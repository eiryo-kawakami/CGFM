#
# Make hourly-correlated generation noise the CGFM default in the evaluation files.
#   forecasts.npz                : mJEPA*  <- point forecasts with knots = 25; originals kept as mJEPA*_ind
#   forecast_samples_midnight.npz: mJEPA*  <- 16 trajectories with knots = 25;  originals kept as mJEPA*_ind
# A one-time backup of each file is written first (*_indep_noise_backup.npz). Safe to run twice.
#
#   python paper_cell/install_corrnoise.py
#
import os
import sys
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
RUNS = ("mJEPA", "mJEPA_s2", "mJEPA_s3")


def install(path, new):
    bak = path.replace(".npz", "_indep_noise_backup.npz")
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    Z = dict(np.load(path))
    for r, v in new.items():
        if r + "_ind" not in Z:
            Z[r + "_ind"] = Z[r]
        if Z[r + "_ind"].shape != v.shape:
            raise RuntimeError(f"{path}: shape mismatch for {r}")
        Z[r] = v
    np.savez_compressed(path, **Z)
    print(f"{path}: replaced {list(new)} (backup {os.path.basename(bak)})")


def main():
    for d in ("./eval_v2_PHAGEval", "./eval_v2_PHAGEtest", "./eval_v2_CGMacros"):
        src = os.path.join(d, "corrnoise", "forecasts_k25.npz")
        if not os.path.exists(src):
            sys.exit(f"missing {src}: run paper_cell/sample_corrnoise.py first")
        K = np.load(src)
        install(os.path.join(d, "forecasts.npz"), {r: K[r] for r in RUNS})
        sp = os.path.join(d, "forecast_samples_midnight.npz")
        if os.path.exists(sp):
            S = np.load(sp)
            if not np.array_equal(S["origin_index"], K["origin_index_mid"]):
                raise RuntimeError(f"{sp}: midnight origins differ")
            install(sp, {r: K[r + "_mid"] for r in RUNS})


if __name__ == "__main__":
    main()
