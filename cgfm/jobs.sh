#!/bin/bash
# =============================================================================
# Training and evaluation jobs for the CGFM paper. Run from this folder (cgfm/):
#
#   bash jobs.sh CGFM CGFM_s2 CGFM_s3       # the main model, 3 seeds
#   bash jobs.sh ablation                   # Full, Base and the leave-one-out variants (see below)
#   bash jobs.sh EVAL CLS SUMMARY           # forecasting evaluation, MLP classification, ablation table
#
# Naming of runs (folder ./exp/v2_<name>):
#   mJEPA (= CGFM)  Full without the JEPA loss; mJEPA_s2 / mJEPA_s3 are seeds 2 and 3
#   Full            all components including the JEPA auxiliary loss
#   Base            none of the components (deterministic decoder, Huber loss, no profile/context/streams/augmentation)
#   m<X>            Full without component X (Amp, Prof, Gen, Aug, Long, SE, JEPA)
#   FullMid / Full10 / Full30   midnight origins only / 10% / 30% of the training persons
#   CGMscratch / CGMft          CGMacros only (5-fold CV by participant) / CGMacros fine-tuning of Full
#   mLN             per-person level normalisation; mLog / mHyp / mLogHyp  hyperglycemia variants
#
# Every Japan-Fukui run uses the same person split (10 folds, fold 0 = test, split seed 42), the same number
# of updates per epoch, the same schedule and the same early stopping.
# =============================================================================
set -e
export TZ=Asia/Tokyo                      # time-of-day features use Japan Standard Time
PY=${PY:-python}

FUKUI=${FUKUI:-../1_Dataset_Foundation_Fukui/dataset_6_Add}            # preprocess_fukui.py output
CGM=${CGM:-../7_Dataset_Prediction_CGMacros/dataset_v2}                 # 2_Fix_Timestamps_CGMacros.py output
SHANGHAI=${SHANGHAI:-../2_Dataset_Classification_Shanghai/dataset_h5}
COLAS=${COLAS:-../3_Dataset_Classification_Colas/dataset_h5}

SPLIT="--n_folds 10 --fold 0 --split_seed 42"
SCHED="--epochs 60 --samples_per_epoch 1000000 --equal_budget --batch_size 256 --lr 2e-4 --warmup_epochs 2 \
       --patience 8 --num_workers 8 --log_every 500 --device cuda --amp"
SCHED_CGM="--epochs 30 --samples_per_epoch 100000 --equal_budget --batch_size 256 --warmup_epochs 1 \
       --patience 6 --num_workers 8 --log_every 100 --device cuda --amp"

COMMON="--hw_inv_locf --ar_lags 24"   # gated AR shortcut, inverse-last-value-error horizon weights
AMP_LOSS="--loss amp"                 # amplitude-preserving loss (W1 + extrema)
PROF="--profile_days 7"               # personal profile of the previous 7 days
GEN="--noise_dim 16 --n_samples 8"    # generative decoder + energy score
AUG="--augment --mask_channel"        # CGM-aware augmentation + observation mask
LONG="--long_days 7"                  # previous 7 days as 168 hourly patch tokens
SE="--state_event"                    # causal slow/fast (state/event) streams
JEPA="--jepa"                         # JEPA masked latent prediction (auxiliary loss)
NO_AMP="--loss huber"; NO_PROF="--profile_days 0"; NO_GEN="--noise_dim 0"   # train_v2.py defaults are on
FULL="$AMP_LOSS $PROF $GEN $AUG $LONG $SE $JEPA"
CGFM="$AMP_LOSS $PROF $GEN $AUG $LONG $SE"
HYP="--hyper_weight 8 --hyper_thr 180 --hyper_frac 0.1"

run () {   # run <name> <args...>   Japan-Fukui pretraining
  local name=v2_$1; shift; mkdir -p ./exp/$name
  echo "=== $name  ($(date)) ==="
  $PY -u train_v2.py --data_path $FUKUI --save_dir ./exp/$name $SPLIT $SCHED $COMMON "$@" 2>&1 | tee ./exp/$name/train.log
}
run_cgm () {   # run_cgm <name> <fold> <args...>   CGMacros 5-fold CV
  local name=v2_$1_f$2; local k=$2; shift 2; mkdir -p ./exp/$name
  echo "=== $name  ($(date)) ==="
  $PY -u train_v2.py --data_path $CGM --save_dir ./exp/$name --n_folds 5 --fold $k --split_seed 42 \
      $SCHED_CGM $COMMON "$@" 2>&1 | tee ./exp/$name/train.log
}

ABLATION="Full Full_s2 Full_s3 Base Base_s2 Base_s3 mAmp mProf mGen mAug mLong mSE FullMid Full10 Full30"
FUKUI_RUNS="mJEPA mJEPA_s2 mJEPA_s3 $ABLATION"

job () {
  case "$1" in
    CGFM|mJEPA) run mJEPA    $CGFM ;;
    CGFM_s2|mJEPA_s2) run mJEPA_s2 $CGFM --seed 2 ;;
    CGFM_s3|mJEPA_s3) run mJEPA_s3 $CGFM --seed 3 ;;
    Full)    run Full    $FULL ;;
    Full_s2) run Full_s2 $FULL --seed 2 ;;
    Full_s3) run Full_s3 $FULL --seed 3 ;;
    Base)    run Base    $NO_AMP $NO_PROF $NO_GEN ;;
    Base_s2) run Base_s2 $NO_AMP $NO_PROF $NO_GEN --seed 2 ;;
    Base_s3) run Base_s3 $NO_AMP $NO_PROF $NO_GEN --seed 3 ;;
    mAmp)    run mAmp    $NO_AMP $PROF $GEN $AUG $LONG $SE $JEPA ;;
    mProf)   run mProf   $AMP_LOSS $NO_PROF $GEN $AUG $LONG $SE $JEPA ;;
    mGen)    run mGen    $AMP_LOSS $PROF $NO_GEN $AUG $LONG $SE $JEPA ;;
    mAug)    run mAug    $AMP_LOSS $PROF $GEN $LONG $SE $JEPA ;;
    mLong)   run mLong   $AMP_LOSS $PROF $GEN $AUG $SE $JEPA ;;
    mSE)     run mSE     $AMP_LOSS $PROF $GEN $AUG $LONG $JEPA ;;
    FullMid) run FullMid $FULL --midnight_only ;;
    Full10)  run Full10  $FULL --subject_frac 0.1 ;;
    Full30)  run Full30  $FULL --subject_frac 0.3 ;;
    CGMscratch) for k in 0 1 2 3 4; do run_cgm CGMscratch $k $FULL --lr 2e-4; done ;;
    CGMft)      for k in 0 1 2 3 4; do run_cgm CGMft $k $FULL --lr 1e-4 --init_ckpt ./exp/v2_Full/best_model.pth; done ;;
    mLN)     run mLN     $CGFM --level_norm ;;
    mLN_s2)  run mLN_s2  $CGFM --level_norm --seed 2 ;;
    mLN_s3)  run mLN_s3  $CGFM --level_norm --seed 3 ;;
    mLog)    run mLog    $CGFM --log_space ;;
    mHyp)    run mHyp    $CGFM $HYP ;;
    mLogHyp) run mLogHyp $CGFM --log_space $HYP ;;
    ablation) for j in $ABLATION CGMscratch CGMft; do job $j; done ;;

    EVAL)   # forecasts of every run at the same origins (CGMacros: all participants; Japan-Fukui: test persons)
      M=""; for r in $FUKUI_RUNS; do [ -f ./exp/v2_$r/best_model.pth ] && M="$M --model $r=./exp/v2_$r/best_model.pth"; done
      CV=""; for r in CGMscratch CGMft; do
        P=""; for k in 0 1 2 3 4; do [ -f ./exp/v2_${r}_f$k/best_model.pth ] && P="$P,./exp/v2_${r}_f$k/best_model.pth"; done
        [ -n "$P" ] && CV="$CV --cv_model $r=${P#,}"; done
      $PY evaluate_horizon_curve.py --sample_path $CGM --save_path ./eval_v2_CGMacros $M $CV --device cuda
      $PY evaluate_horizon_curve.py --sample_path $FUKUI --save_path ./eval_v2_PHAGEtest $M \
          --eval_subjects_from ./exp/v2_mJEPA/best_model.pth --eval_split test --max_origins 100000 --device cuda
      $PY evaluate_horizon_curve.py --sample_path $FUKUI --save_path ./eval_v2_PHAGEval \
          --model mJEPA=./exp/v2_mJEPA/best_model.pth --model mJEPA_s2=./exp/v2_mJEPA_s2/best_model.pth \
          --model mJEPA_s3=./exp/v2_mJEPA_s3/best_model.pth \
          --eval_subjects_from ./exp/v2_mJEPA/best_model.pth --eval_split val --max_origins 20000 --device cuda
      for E in ./eval_v2_CGMacros ./eval_v2_PHAGEtest; do $PY compare_models.py --eval_dir $E --ref Full; done ;;
    EVAL_EXTRA)   # runs evaluated later at the same origins (level normalisation, hyperglycemia variants)
      M=""; for r in mLN mLN_s2 mLN_s3 mLog mHyp mLogHyp; do [ -f ./exp/v2_$r/best_model.pth ] && M="$M --model $r=./exp/v2_$r/best_model.pth"; done
      $PY eval_on_origins.py --eval_dir ./eval_v2_CGMacros  --sample_path $CGM   $M
      $PY eval_on_origins.py --eval_dir ./eval_v2_PHAGEtest --sample_path $FUKUI $M ;;

    CLS)    # frozen features of external cohorts; MLP readout (v2 features) and linear probe (v3 features)
      for r in $FUKUI_RUNS mLN mLN_s2 mLN_s3; do
        [ -f ./exp/v2_$r/best_model.pth ] || continue
        $PY extract_features_v3.py --model_ckpt ./exp/v2_$r/best_model.pth --data_path $SHANGHAI --save_path ./feature_v3/$r/shanghai
        $PY extract_features_v3.py --model_ckpt ./exp/v2_$r/best_model.pth --data_path $COLAS    --save_path ./feature_v3/$r/colas
        $PY extract_features_v2.py --model_ckpt ./exp/v2_$r/best_model.pth --data_path $SHANGHAI --save_path ./feature_v2/$r/shanghai
        $PY extract_features_v2.py --model_ckpt ./exp/v2_$r/best_model.pth --data_path $COLAS    --save_path ./feature_v2/$r/colas
        for t in 1vs2 mic mac; do
          $PY classification.py --dataset shanghai --task $t --feature_path ./feature_v2/$r/shanghai \
              --save_dir ./result_v2/$r/classification_shanghai_$t --batch_size 16 --epoch 300 \
              --learn_rate 1e-4 --early_stop_patience 30 --seed 3333
        done
        $PY classification.py --dataset colas --task t2d --feature_path ./feature_v2/$r/colas \
            --save_dir ./result_v2/$r/classification_colas_t2d --batch_size 16 --epoch 300 \
            --learn_rate 1e-4 --early_stop_patience 30 --seed 3333
      done
      if [ -f ./exp/v2_Full/best_model.pth ]; then   # Full encoding each day without its history
        $PY extract_features_v2.py --model_ckpt ./exp/v2_Full/best_model.pth --data_path $SHANGHAI --save_path ./feature_v2/Full_nohist/shanghai --no_history
        $PY extract_features_v2.py --model_ckpt ./exp/v2_Full/best_model.pth --data_path $COLAS    --save_path ./feature_v2/Full_nohist/colas --no_history
        for t in 1vs2 mic mac; do $PY classification.py --dataset shanghai --task $t --feature_path ./feature_v2/Full_nohist/shanghai \
            --save_dir ./result_v2/Full_nohist/classification_shanghai_$t --batch_size 16 --epoch 300 --learn_rate 1e-4 --early_stop_patience 30 --seed 3333; done
        $PY classification.py --dataset colas --task t2d --feature_path ./feature_v2/Full_nohist/colas \
            --save_dir ./result_v2/Full_nohist/classification_colas_t2d --batch_size 16 --epoch 300 --learn_rate 1e-4 --early_stop_patience 30 --seed 3333
      fi
      $PY linear_probe_v3.py --runs Full Full_s2 Full_s3 mJEPA mJEPA_s2 mJEPA_s3 --out ./readout_v3
      $PY linear_probe_v3.py --runs mJEPA mJEPA_s2 mJEPA_s3 mLN mLN_s2 mLN_s3 --out ./readout_v3_ln ;;
    SUMMARY) $PY ablation_summary.py --runs $FUKUI_RUNS CGMscratch CGMft Full_nohist --out ./ablation_summary ;;
    *) echo "unknown job $1"; exit 1 ;;
  esac
}
[ $# -eq 0 ] && { sed -n '2,20p' "$0"; exit 1; }
for j in "$@"; do job $j; done
