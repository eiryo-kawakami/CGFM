#!/bin/bash
# Reproduce every number, table and figure of the paper, in order. Run from this folder (cgfm/).
# Requires the preprocessed datasets (see ../README.md), a CUDA GPU, and two Python environments:
#   PY       environment from requirements.txt          (default: python)
#   PY_TSFM  environment from requirements_tsfm.txt     (Chronos-2 and TimesFM-2.5)
# Training all runs takes several days on one GPU; each step can also be run on its own.
set -e
cd "$(dirname "$0")"
export TZ=Asia/Tokyo
PY=${PY:-python}; PY_TSFM=${PY_TSFM:-python}; export PY
FUKUI=${FUKUI:-../1_Dataset_Foundation_Fukui/dataset_6_Add}
CGM=${CGM:-../7_Dataset_Prediction_CGMacros/dataset_v2}

# 1. training: CGFM (3 seeds), ablations, level normalisation, hyperglycemia variants
bash jobs.sh CGFM CGFM_s2 CGFM_s3 ablation mLN mLN_s2 mLN_s3 mLog mHyp mLogHyp

# 2. forecasts at fixed origins (models, training-free rules, Japan-Fukui ridge, zero-shot TSFMs)
bash jobs.sh EVAL EVAL_EXTRA
$PY train_ridge_long.py
TORCH_DISABLE_NATIVE_JIT=1 $PY_TSFM evaluate_tsfm_horizon.py --eval_dir ./eval_v2_PHAGEval  --sample_path $FUKUI --contexts 672 --ref mJEPA
TORCH_DISABLE_NATIVE_JIT=1 $PY_TSFM evaluate_tsfm_horizon.py --eval_dir ./eval_v2_PHAGEtest --sample_path $FUKUI --ref mJEPA
TORCH_DISABLE_NATIVE_JIT=1 $PY_TSFM evaluate_tsfm_horizon.py --eval_dir ./eval_v2_CGMacros  --sample_path $CGM   --ref mJEPA

# 3. hourly-correlated generation noise for CGFM samples, next-day metrics, online-weighted combinations
$PY paper_cell/sample_corrnoise.py --sets CGMacros PHAGEtest PHAGEval --knots 0 25
$PY paper_cell/install_corrnoise.py
$PY evaluate_nextday_metrics.py --eval_dir ./eval_v2_CGMacros
$PY evaluate_nextday_metrics.py --eval_dir ./eval_v2_PHAGEtest
$PY evaluate_dro_ensemble.py --partners ar profile
$PY evaluate_dro_ensemble.py --partners chronos2_672
$PY make_paper_ensemble.py

# 4. classification with frozen embeddings, ablation table, glycemic strata
bash jobs.sh CLS SUMMARY
$PY paper_cell/extract_feats_corrnoise.py
$PY stratify_glycemia.py --out ./stratified_glycemia_v2 \
    --extra mLog=levelnorm/forecasts_new.npz:mLog mHyp=levelnorm/forecasts_new.npz:mHyp mLogHyp=levelnorm/forecasts_new.npz:mLogHyp

# 5. paper numbers and figures (paper_cell/tables, paper_cell/figs)
for p in compute_nextday compute_ablation compute_classification make_examples make_fig_forecast make_fig_nextday \
         make_fig_ablation make_fig_classification make_fig_roughness make_fig1 make_graphical_abstract; do
  echo "--- $p"; $PY paper_cell/$p.py
done
