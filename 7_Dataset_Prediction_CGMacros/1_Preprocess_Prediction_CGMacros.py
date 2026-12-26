# -*- coding: utf-8 -*-
"""
Preprocess CGMacros CSV files for 24 h -> next 24 h CGM forecasting.

Designed to match the H5 interface used by the Shanghai preprocessing:
    data        [96]
    label       [96]
    data_stamp  [96]
    label_stamp [96]

Key difference from Shanghai:
CGMacros harmonized CSV files are on a 1-minute grid, so we explicitly
sample them to a 15-minute grid (96 points/day) before creating windows.

Default glucose source: "Libre GL".
You can switch to "Dexcom GL" with --glucose_col "Dexcom GL".

Example:
    python 1_Preprocess_Prediction_CGMacros.py \
        --data_path /path/to/CGMacros_csv \
        --save_path ./dataset_cgmacros \
        --glucose_col "Libre GL"
"""

import os
import argparse
import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


EXPECTED_POINTS_PER_DAY = 96
TARGET_FREQ_MINUTES = 15


def find_csv_files(path: str):
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Input file is not CSV: {path}")
        return [str(path)]

    files = []
    for p in path.rglob("*.csv"):
        if not p.name.startswith("._") and not p.name.startswith("."):
            files.append(str(p))
    return sorted(files)


def to_unix_seconds(dt_index: pd.DatetimeIndex) -> np.ndarray:
    """Convert naive local clock times to Unix seconds.

    FIX (2026-11): the previous version used dt_index.astype("int64"), which
    treats naive times as UTC. The model's time features are computed with
    datetime.fromtimestamp() (server local time, UTC+9), so CGMacros clock
    times were shifted by +9 h (each day appeared to start at 09:00).

    Here we use the same convention as the PHAGE / Shanghai / Colas pipelines:
    naive datetime -> .timestamp() (interpreted in the server's local time zone),
    so datetime.fromtimestamp() gives back exactly the original clock time.
    """
    return np.asarray(
        [int(t.to_pydatetime().timestamp()) for t in dt_index],
        dtype=np.int64,
    )


def check_clock_roundtrip(dt_index: pd.DatetimeIndex, stamps: np.ndarray):
    """Abort if fromtimestamp(stamp) does not return the original clock time."""
    for t, s in zip(dt_index[[0, -1]], stamps[[0, -1]]):
        back = datetime.datetime.fromtimestamp(float(s))
        if (back.hour, back.minute) != (t.hour, t.minute):
            raise RuntimeError(
                f"Clock round-trip failed: {t} -> {s} -> {back}. "
                "Time-of-day features would be shifted."
            )


def build_15min_series(
    df: pd.DataFrame,
    timestamp_col: str,
    glucose_col: str,
    max_interp_gap_minutes: int = 30,
):
    """Convert one CGMacros table to a regular 15-minute glucose series.

    Steps
    -----
    1. Parse Timestamp and selected glucose column.
    2. Sort and merge duplicate timestamps by mean.
    3. Reindex to a 1-minute grid.
    4. Linearly interpolate short missing gaps only.
    5. Start from the first midnight after recording begins.
    6. Sample exact 15-minute points: 00:00, 00:15, ..., 23:45.

    Long gaps remain NaN and any 48-h training/evaluation pair containing
    NaN is skipped later rather than fabricating a long glucose segment.
    """

    if timestamp_col not in df.columns:
        raise KeyError(
            f"Timestamp column '{timestamp_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )
    if glucose_col not in df.columns:
        raise KeyError(
            f"Glucose column '{glucose_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    stamp = pd.to_datetime(df[timestamp_col], errors="coerce")
    glucose = pd.to_numeric(df[glucose_col], errors="coerce")

    tmp = pd.DataFrame({"timestamp": stamp, "glucose": glucose})
    tmp = tmp.dropna(subset=["timestamp"])
    tmp = tmp.sort_values("timestamp")

    # If duplicate timestamps exist, average their glucose values.
    tmp = tmp.groupby("timestamp", as_index=False)["glucose"].mean()

    if len(tmp) == 0:
        return pd.Series(dtype=np.float32)

    tmp = tmp.set_index("timestamp")

    # Construct a complete 1-minute grid because the distributed CGMacros
    # harmonized files are minute-level tables.
    minute_index = pd.date_range(
        start=tmp.index.min().floor("min"),
        end=tmp.index.max().floor("min"),
        freq="1min",
    )

    glucose_1min = tmp["glucose"].reindex(minute_index)

    # Linear interpolation only across relatively short gaps.
    # limit_area='inside' avoids extrapolating before the first or after
    # the last observed glucose value.
    if max_interp_gap_minutes > 0:
        glucose_1min = glucose_1min.interpolate(
            method="time",
            limit=max_interp_gap_minutes,
            limit_area="inside",
        )

    # Align days to midnight. If the recording already begins exactly at
    # midnight, keep that midnight; otherwise use the next midnight.
    first_time = glucose_1min.index[0]
    if (
        first_time.hour == 0
        and first_time.minute == 0
        and first_time.second == 0
    ):
        first_midnight = first_time
    else:
        first_midnight = first_time.normalize() + pd.Timedelta(days=1)

    last_time = glucose_1min.index[-1]
    if first_midnight > last_time:
        return pd.Series(dtype=np.float32)

    index_15min = pd.date_range(
        start=first_midnight,
        end=last_time,
        freq=f"{TARGET_FREQ_MINUTES}min",
    )

    glucose_15min = glucose_1min.reindex(index_15min)
    glucose_15min = glucose_15min.astype(np.float32)

    return glucose_15min


def save_prediction_pairs(
    glucose_15min: pd.Series,
    subject_name: str,
    save_path: str,
):
    """Create non-overlapping Day j -> Day j+1 H5 samples."""

    os.makedirs(save_path, exist_ok=True)

    # Only full calendar days are considered. The 15-min series starts at
    # 00:00, so consecutive blocks of 96 points are calendar-day aligned.
    num_full_days = len(glucose_15min) // EXPECTED_POINTS_PER_DAY
    num_pairs_possible = max(0, num_full_days - 1)

    saved = 0
    skipped_nan = 0

    for j in range(num_pairs_possible):
        start_data = j * EXPECTED_POINTS_PER_DAY
        end_data = (j + 1) * EXPECTED_POINTS_PER_DAY
        end_label = (j + 2) * EXPECTED_POINTS_PER_DAY

        data_s = glucose_15min.iloc[start_data:end_data]
        label_s = glucose_15min.iloc[end_data:end_label]

        if len(data_s) != 96 or len(label_s) != 96:
            continue

        # Do not train/test on 48-h pairs containing unresolved long gaps.
        if data_s.isna().any() or label_s.isna().any():
            skipped_nan += 1
            continue

        data_sample = data_s.to_numpy(dtype=np.float32)
        label_sample = label_s.to_numpy(dtype=np.float32)
        data_stamp = to_unix_seconds(data_s.index)
        label_stamp = to_unix_seconds(label_s.index)
        check_clock_roundtrip(data_s.index, data_stamp)
        check_clock_roundtrip(label_s.index, label_stamp)

        if not (
            data_sample.shape == (96,)
            and label_sample.shape == (96,)
            and data_stamp.shape == (96,)
            and label_stamp.shape == (96,)
        ):
            raise ValueError(
                "Unexpected prediction sample shape: "
                f"data={data_sample.shape}, label={label_sample.shape}, "
                f"data_stamp={data_stamp.shape}, label_stamp={label_stamp.shape}"
            )

        out_name = f"{subject_name}_({j}).h5"
        out_path = os.path.join(save_path, out_name)

        with h5py.File(out_path, "w") as f:
            f["data"] = data_sample
            f["label"] = label_sample
            f["data_stamp"] = data_stamp
            f["label_stamp"] = label_stamp

            # Metadata does not affect your current loader, but makes the
            # generated files self-describing.
            f.attrs["subject"] = subject_name
            f.attrs["source"] = "CGMacros"
            f.attrs["sampling_minutes"] = TARGET_FREQ_MINUTES
            f.attrs["stamp_convention"] = "naive local clock -> datetime.timestamp() (server local tz)"

        saved += 1

    return num_full_days, num_pairs_possible, saved, skipped_nan


def describe_series(series: pd.Series):
    valid = series.dropna()
    if len(valid) == 0:
        return {
            "n": 0,
            "min": np.nan,
            "max": np.nan,
            "below70_percent": np.nan,
        }

    arr = valid.to_numpy(dtype=np.float64)
    return {
        "n": len(arr),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "below70_percent": float(np.mean(arr < 70.0) * 100.0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        # required=True,
        default="./cgmacros-a-scientific-dataset-for-personalized-nutrition-and-diet-monitoring-1.0.0/CGMacros/",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="./dataset_v2/",
    )
    parser.add_argument(
        "--timestamp_col",
        type=str,
        default="Timestamp",
    )
    parser.add_argument(
        "--glucose_col",
        type=str,
        default="Libre GL",
        choices=["Libre GL", "Dexcom GL"],
        help=(
            "CGM source. Libre GL is recommended as the default here because "
            "the provided sample has complete Libre values and it matches the "
            "15-min target cadence naturally."
        ),
    )
    parser.add_argument(
        "--max_interp_gap_minutes",
        type=int,
        default=30,
        help=(
            "Maximum consecutive missing minutes filled by linear interpolation. "
            "Longer gaps remain NaN and affected 48-h pairs are skipped."
        ),
    )

    args = parser.parse_args()

    files = find_csv_files(args.data_path)
    if len(files) == 0:
        raise RuntimeError(f"No CSV files found under: {args.data_path}")

    os.makedirs(args.save_path, exist_ok=True)

    print("CGMacros preprocessing")
    print("======================")
    print("Input files:", len(files))
    print("Glucose column:", args.glucose_col)
    print("Target cadence: 15 minutes (96 points/day)")
    print("Save path:", os.path.abspath(args.save_path))
    print()

    total_saved = 0

    for i, csv_path in enumerate(files, start=1):
        subject_name = Path(csv_path).stem
        print(f"[{i:03d}/{len(files):03d}] {subject_name}")

        df = pd.read_csv(csv_path)

        glucose_15min = build_15min_series(
            df=df,
            timestamp_col=args.timestamp_col,
            glucose_col=args.glucose_col,
            max_interp_gap_minutes=args.max_interp_gap_minutes,
        )

        if len(glucose_15min) == 0:
            print("  -> No usable data after preprocessing. Skip.\n")
            continue

        stats = describe_series(glucose_15min)
        print(
            "  15-min range:",
            glucose_15min.index[0],
            "->",
            glucose_15min.index[-1],
        )
        print(
            f"  Points={len(glucose_15min)}, valid={stats['n']}, "
            f"min={stats['min']:.1f}, max={stats['max']:.1f}, "
            f"Below70={stats['below70_percent']:.2f}%"
        )

        full_days, possible_pairs, saved, skipped_nan = save_prediction_pairs(
            glucose_15min=glucose_15min,
            subject_name=subject_name,
            save_path=args.save_path,
        )

        total_saved += saved
        print(
            f"  Full days={full_days}, possible pairs={possible_pairs}, "
            f"saved={saved}, skipped_for_gap={skipped_nan}\n"
        )

    print("Done.")
    print("Total H5 prediction samples saved:", total_saved)


if __name__ == "__main__":
    main()
