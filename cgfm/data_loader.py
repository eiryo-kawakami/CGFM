#
# Dataloader for Diabetes Task.
# Xuyang ZHAO
# Glucose + time(sin/cos) version
#

import h5py
import torch
import numpy as np

from torch.utils.data import Dataset
from utils import build_time_features_from_unix_seconds



class CGM24hDataset(Dataset):
    """
    h5 keys:
      data        : [96]
      label       : [96]
      data_stamp  : [96]
      label_stamp : [96]

    Returns:
      x                : [96,3]
                         [glucose, sin(time), cos(time)]
      future_time_feat : [96,2]
      y                : [96]
    """

    def __init__(self, file_list, mean, std):
        self.file_list = file_list
        self.mean = float(mean)
        self.std = float(std)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]

        with h5py.File(path, "r") as f:
            past = f["data"][()].astype(np.float32)
            future = f["label"][()].astype(np.float32)
            past_stamp = f["data_stamp"][()]
            future_stamp = f["label_stamp"][()]

        if past.ndim != 1 or future.ndim != 1:
            raise ValueError(
                f"Expected 1D arrays, got data={past.shape}, "
                f"label={future.shape}, file={path}"
            )

        if len(past) != 96 or len(future) != 96:
            raise ValueError(
                f"Expected 96 points, got data={len(past)}, "
                f"label={len(future)}, file={path}"
            )

        if len(past_stamp) != 96 or len(future_stamp) != 96:
            raise ValueError(
                f"Expected 96 timestamps, got data_stamp={len(past_stamp)}, "
                f"label_stamp={len(future_stamp)}, file={path}"
            )

        if not np.all(np.isfinite(past)):
            raise ValueError(f"NaN/Inf in past glucose: {path}")

        if not np.all(np.isfinite(future)):
            raise ValueError(f"NaN/Inf in future glucose: {path}")

        # Normalize glucose using training-set statistics.
        past_norm = (past - self.mean) / self.std
        future_norm = (future - self.mean) / self.std

        # Keep only clock-time features; delta glucose is removed.
        past_time_feat = build_time_features_from_unix_seconds(
            past_stamp
        )
        future_time_feat = build_time_features_from_unix_seconds(
            future_stamp
        )

        # x = glucose + sin(time) + cos(time)
        x = np.concatenate(
            [
                past_norm[:, None],   # [96,1]
                past_time_feat,       # [96,2]
            ],
            axis=1,
        ).astype(np.float32)          # [96,3]

        y = future_norm.astype(np.float32)
        future_time_feat = future_time_feat.astype(np.float32)

        return (
            torch.from_numpy(x),                 # [96,3]
            torch.from_numpy(future_time_feat),  # [96,2]
            torch.from_numpy(y),                 # [96]
        )



class CGMFeatureDataset(Dataset):
    """
    Dataset for feature extraction.

    Required h5 keys:
      data       : [96]
      data_stamp : [96]

    Returns:
      x         : [96,3]
                  [glucose, sin(time), cos(time)]
      file_path : str
    """

    def __init__(self, file_list, mean, std):
        self.file_list = file_list
        self.mean = float(mean)
        self.std = float(std)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]

        with h5py.File(path, "r") as f:
            past = f["data"][()].astype(np.float32)
            past_stamp = f["data_stamp"][()]

        if past.ndim != 1:
            raise ValueError(
                f"Expected 1D data, got {past.shape}, file={path}"
            )

        if len(past) != 96 or len(past_stamp) != 96:
            raise ValueError(
                f"Expected 96 points/timestamps, "
                f"got data={len(past)}, stamp={len(past_stamp)}, file={path}"
            )

        if not np.all(np.isfinite(past)):
            raise ValueError(f"NaN/Inf in glucose: {path}")

        past_norm = (past - self.mean) / self.std

        past_time_feat = build_time_features_from_unix_seconds(
            past_stamp
        )

        x = np.concatenate(
            [
                past_norm[:, None],   # [96,1]
                past_time_feat,       # [96,2]
            ],
            axis=1,
        ).astype(np.float32)          # [96,3]

        return torch.from_numpy(x), path



class Dataset_Downstream(Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        with h5py.File(self.data[index], "r") as f:
            feature = f["feature"][()]

        feature = np.asarray(feature, dtype=np.float32).reshape(-1)

        if np.isnan(feature).any():
            raise ValueError("NaN feature: {}".format(self.data[index]))

        if np.isinf(feature).any():
            raise ValueError("Inf feature: {}".format(self.data[index]))

        return feature, int(self.label[index])


