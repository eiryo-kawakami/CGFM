# CGFM: a compact CGM foundation model

Code for the paper *"A compact CGM foundation model for short-term and next-day glucose forecasting
and complication screening, benchmarked against simple personal rules and zero-shot time-series models"*
(Zhao et al., medRxiv, 2026).

CGFM is a 0.73-million-parameter generative transformer that reads the last 24 h of continuous glucose monitoring
(CGM) at 15-min resolution, the glucose at the same clock time on the previous 7 days and the previous 7 days as
hourly patches, and samples trajectories for the next 24 h.

This repository contains code only. **No participant data and no trained model weights are included.**
The Japan-Fukui pretraining data are not publicly available because of participant privacy and the terms of consent.

## Layout

| Folder | Contents |
|---|---|
| `1_Dataset_Foundation_Fukui/` | `preprocess_fukui.py`: raw Japan-Fukui readings -> segments on a 15-min grid |
| `7_Dataset_Prediction_CGMacros/` | CGMacros preprocessing (external forecasting cohort) |
| `2_Dataset_Classification_Shanghai/` | Shanghai T1DM/T2DM preprocessing (classification) |
| `3_Dataset_Classification_Colas/` | Colás cohort preprocessing (incident type 2 diabetes) |
| `cgfm/` | model (`model_v2.py`), training (`train_v2.py`), evaluation, combination, classification |
| `cgfm/paper_cell/` | scripts that compute the paper's numbers and draw its figures |

The relative paths in the scripts assume this layout (run everything in `cgfm/` from inside that folder).

## Environment

```
python -m venv venv_cgm  && venv_cgm/bin/pip install -r requirements.txt
python -m venv venv_tsfm && venv_tsfm/bin/pip install -r requirements_tsfm.txt   # Chronos-2, TimesFM-2.5
```

A CUDA GPU is needed for training. Time-of-day features use Japan Standard Time (`TZ=Asia/Tokyo`, set by the scripts).

## Data

1. **Japan-Fukui** (not public). `preprocess_fukui.py` expects a CSV with columns `patient_id`, `recorded_at`, `glucose`:
   `TZ=Asia/Tokyo python preprocess_fukui.py <raw.csv> ./dataset_6_Add`
2. **CGMacros** (PhysioNet, Das et al., *Sci Data* 2025). In `7_Dataset_Prediction_CGMacros/`:
   `python 1_Preprocess_Prediction_CGMacros.py --data_path <CGMacros folder> --save_path ./dataset`, then
   `python 2_Fix_Timestamps_CGMacros.py --src ./dataset --dst ./dataset_v2`
3. **Shanghai T1DM/T2DM** (Zhao et al., *Sci Data* 2023). Place the recordings and summary sheets in
   `2_Dataset_Classification_Shanghai/raw/` and run `python run_preprocess_local.py` (writes `dataset_h5/`).
4. **Colás** (Colás et al., *PLoS One* 2019, supplementary S1). Place the files in `3_Dataset_Classification_Colas/S1/`,
   run `python 1_Change_Name.py` and then `python run_preprocess_local.py` (writes `dataset_h5/`).

## Running

```
cd cgfm
PY=../venv_cgm/bin/python PY_TSFM=../venv_tsfm/bin/python bash run_paper.sh
```

`run_paper.sh` lists every step in order; `jobs.sh` holds the training configuration of each run
(`bash jobs.sh` prints the run names). The main model is the run `mJEPA` (seeds `mJEPA_s2`, `mJEPA_s3`).

| Paper item | Produced by |
|---|---|
| Forecast accuracy by horizon (Fig. 2) | `evaluate_horizon_curve.py`, `evaluate_tsfm_horizon.py`, `train_ridge_long.py`, `paper_cell/make_fig_forecast.py` |
| Combination with personal rules (Fig. 3) | `evaluate_dro_ensemble.py`, `make_paper_ensemble.py` |
| Next-day metrics (Fig. 4, Fig. S1) | `paper_cell/sample_corrnoise.py`, `evaluate_nextday_metrics.py`, `paper_cell/compute_nextday.py` |
| Ablations (Fig. 5) | `jobs.sh ablation`, `paper_cell/compute_ablation.py` |
| Embeddings and classification (Fig. 6) | `extract_features_v3.py`, `linear_probe_v3.py`, `classification.py`, `paper_cell/compute_classification.py` |
| Glycemic strata, hyperglycemia variants (Tables S1, S2) | `stratify_glycemia.py` |

**CGMformer comparison.** CGMformer embeddings were computed with the official CGMformer code and published weights
(Lu et al., *Natl Sci Rev* 2025), which are not redistributed here. Save them under `../4_CGMFormer_Repeat/feature`
and run `classification.py` on them with `--save_dir ./result_repeat/classification_<dataset>_<task>` before
`paper_cell/compute_classification.py`.

## Citation

Zhao X, Chida K, Masuyama A, Kobayashi Y, Iwasa K, Fujino K, Tokunaga S, Kawakami E. A compact CGM foundation model for short-term and next-day
glucose forecasting and complication screening, benchmarked against simple personal rules and zero-shot time-series models. medRxiv (2026).

Code: https://github.com/eiryo-kawakami/CGFM

## License

The code is released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (`LICENSE`, `NOTICE`).
Trained model weights and the Japan-Fukui data are not included and are not covered by this license.
