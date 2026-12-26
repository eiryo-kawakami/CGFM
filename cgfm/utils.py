#
# Common utilities for CGM Transformer project
# Xuyang ZHAO
#

import os
import h5py
import torch
import random

import numpy as np
import torch.nn as nn

from sklearn import metrics
from datetime import datetime
from sklearn.metrics import roc_auc_score



def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def find_all_suffix(path: str, suffix: str, verbose: bool = False) -> list:
    result = []

    if not suffix.startswith("."):
        suffix = "." + suffix

    for root, _, files in os.walk(path, topdown=False):
        for file in files:
            if suffix in file:
                file_path = os.path.join(root, file)
                result.append(file_path)

                if verbose:
                    print(file_path)

    return result



def find_all_h5(path):
    file_list = []

    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith(".h5") and not f.startswith("._"):
                file_list.append(os.path.join(root, f))

    file_list.sort()

    return file_list



def del_hidden(in_list):
    out = []

    for x in in_list:
        name = os.path.basename(x)

        if not name.startswith("._"):
            out.append(x)

    return out



def extract_ele(in_list, ext_ele):
    return [x for x in in_list if ext_ele in x]



def split_train_val(file_list, train_ratio=0.9, seed=42):
    """
    Randomly split all H5 files into train / validation sets.
    """
    file_list = file_list.copy()

    rng = random.Random(seed)
    rng.shuffle(file_list)

    n = len(file_list)
    n_train = int(n * train_ratio)

    train_files = file_list[:n_train]
    val_files = file_list[n_train:]

    return train_files, val_files



def estimate_mean_std(file_list, max_files=50000):
    """
    Estimate normalization statistics from training data only.
    Both past data and future label are included.
    """
    vals = []

    for path in file_list[:max_files]:
        with h5py.File(path, "r") as f:
            x = f["data"][()].astype(np.float32)
            y = f["label"][()].astype(np.float32)

        vals.append(x.reshape(-1))
        vals.append(y.reshape(-1))

    if len(vals) == 0:
        raise RuntimeError("Cannot estimate mean/std from an empty file list.")

    vals = np.concatenate(vals)

    mean = float(vals.mean())
    std = float(vals.std() + 1e-6)

    return mean, std



def build_time_features_from_unix_seconds(stamp_array):
    """
    stamp_array: [L], Unix timestamp array in seconds

    returns:
        [L, 2] -> sin(time-of-day), cos(time-of-day)
    """
    idx_list = []

    for ts in stamp_array:
        dt = datetime.fromtimestamp(float(ts))
        idx = dt.hour * 4 + dt.minute // 15
        idx_list.append(idx)

    idx_arr = np.asarray(idx_list, dtype=np.float32)

    angle = 2.0 * np.pi * idx_arr / 96.0

    sin_t = np.sin(angle)
    cos_t = np.cos(angle)

    return np.stack(
        [sin_t, cos_t],
        axis=-1
    ).astype(np.float32)



def denorm(x, mean, std):
    return x * std + mean



def unix_to_str(ts):
    return datetime.fromtimestamp(
        float(ts)
    ).strftime("%m-%d %H:%M")



def pearson_correlation(pred, target, eps=1e-8):
    """
    Calculate Pearson correlation independently for each sample,
    then average across the batch.

    pred   : [B, L]
    target : [B, L]
    """
    pred_mean = torch.mean(pred, dim=1, keepdim=True)
    target_mean = torch.mean(target, dim=1, keepdim=True)

    pred_centered = pred - pred_mean
    target_centered = target - target_mean

    numerator = torch.sum(
        pred_centered * target_centered,
        dim=1
    )

    denominator = torch.sqrt(
        torch.sum(pred_centered ** 2, dim=1)
        * torch.sum(target_centered ** 2, dim=1)
    )

    corr = numerator / (denominator + eps)

    return torch.mean(corr)



def evaluation_2_class(targets_total, predicted_total, outputs_total):
    probs = nn.Softmax(dim=1)(outputs_total)[:, 1]

    y_true = targets_total.detach().cpu().numpy()
    y_pred = predicted_total.detach().cpu().numpy()
    y_prob = probs.detach().cpu().numpy()

    tn, fp, fn, tp = metrics.confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    acc = (tn + tp) / max(tn + fp + fn + tp, 1)
    pre = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    spe = tn / max(tn + fp, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)

    if len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, y_prob)
    else:
        auc = np.nan

    return (tn, fp, fn, tp,
            acc * 100., pre * 100., rec * 100.,
            spe * 100., f1 * 100., auc * 100.
            )


