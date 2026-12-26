#
# Day features (extract_features_v3.py) with hourly-correlated generation noise. Only the "gen" key (summaries of
# sampled next days) depends on the noise; fine / all / obs are identical to feature_v3/<run>.
#
#   TZ=Asia/Tokyo python paper_cell/extract_feats_corrnoise.py
#   -> feature_v3/<run>_hn/{shanghai,colas}   (run = mJEPA, mJEPA_s2, mJEPA_s3)
#
import os
import sys
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import evaluate_horizon_curve as E  # noqa: E402

_orig = E.load_ckpt


def load_ckpt_hourly(path, device):
    M = _orig(path, device)
    M["model"].noise_local_knots = 25
    return M


E.load_ckpt = load_ckpt_hourly
DATA = {"shanghai": "../2_Dataset_Classification_Shanghai/dataset_h5",
        "colas": "../3_Dataset_Classification_Colas/dataset_h5"}
for run in ("mJEPA", "mJEPA_s2", "mJEPA_s3"):
    for ds, path in DATA.items():
        sys.argv = ["extract_features_v3.py", "--model_ckpt", f"./exp/v2_{run}/best_model.pth",
                    "--data_path", path, "--save_path", f"./feature_v3/{run}_hn/{ds}"]
        runpy.run_path("extract_features_v3.py", run_name="__main__")
