#
# Preproce for Diabetes Data.
# Xuyang ZHAO
# Sep 20, 2025
#
# Modified:
# 1. Keep the original Colas preprocessing strategy.
# 2. Missing CGM values are completed by linear interpolation.
# 3. No additional 00:00 alignment is performed because the recordings
#    already start around 00:00.
# 4. Downsample original ~5-min CGM to ~15-min by taking every 3rd point.
# 5. Save raw glucose and timestamp separately:
#       data       : [96]
#       data_stamp : [96]
#    The DataLoader will later convert data_stamp to sin/cos time features.
#

import os
import csv
import h5py
import datetime

import numpy as np
import pandas as pd

from utils import unique_keep_order, find_all_suffix, extract_ele, del_hidden



PATH = './S1/'

file_all = find_all_suffix(PATH, '.csv')
file_all = del_hidden(file_all)
file_all.sort()

print('Number of Files: ', len(file_all), end='\n\n')



SAVE_PATH = './dataset_h5/'

if not os.path.isdir(SAVE_PATH):
    os.mkdir(SAVE_PATH)



data = []

with open(
    './S1/clinical_data.txt',
    "r",
    encoding="utf-8"
) as f:
    for line in f:
        parts = line.strip().split()
        data.append(parts)

del data[0]
print(len(data))



def parse_time_to_seconds(time_value):
    """
    Convert time-of-day such as '00:01:42' to seconds from midnight.
    """
    t = pd.to_datetime(str(time_value), errors='coerce')

    if pd.isna(t):
        return np.nan

    return (
        int(t.hour) * 3600
        + int(t.minute) * 60
        + int(t.second)
    )



def seconds_to_unix_timestamp(seconds_array):
    """
    Convert a time-of-day sequence to Unix timestamps using a fixed dummy date.

    The original Colas files contain clock time but no calendar date.
    A new day is detected whenever clock time wraps across midnight.

    The actual calendar date has no modeling meaning; the downstream
    DataLoader only uses hour/minute to generate sin/cos time features.
    """
    base_date = datetime.datetime(2020, 1, 1)

    timestamps = []

    previous_seconds = None
    day_offset = 0

    for sec in seconds_array:
        sec = int(sec)

        if previous_seconds is not None and sec < previous_seconds:
            day_offset += 1

        dt = (
            base_date
            + datetime.timedelta(days=day_offset)
            + datetime.timedelta(seconds=sec)
        )

        timestamps.append(int(dt.timestamp()))
        previous_seconds = sec

    return np.asarray(timestamps, dtype=np.int64)



for i in range(len(file_all)):
    print(
        str(i+1).zfill(3),
        file_all[i].split('/')[-1].split('.')[0],
        end=' '
    )

    df = pd.read_csv(file_all[i])

    # Original columns:
    #   column 1 -> time
    #   column 2 -> glucose
    time_raw = df.iloc[:, 1]
    cgm = pd.to_numeric(df.iloc[:, 2], errors='coerce')

    # Replace Inf / -Inf with NaN.
    cgm = cgm.replace([np.inf, -np.inf], np.nan)

    # Fill missing CGM values by linear interpolation.
    cgm = cgm.interpolate(
        method='linear',
        limit_direction='both'
    )

    time_seconds = np.asarray(
        [parse_time_to_seconds(x) for x in time_raw],
        dtype=np.float64
    )

    # Keep only rows with valid time and CGM.
    valid = (
        np.isfinite(time_seconds)
        & np.isfinite(cgm.to_numpy())
    )

    cgm = cgm.to_numpy(dtype=np.float32)[valid]
    time_seconds = time_seconds[valid]

    print(len(cgm), end=' ')

    # ------------------------------------------------------------
    # Keep the original preprocessing strategy:
    # no extra 00:00 alignment.
    #
    # The Colas recordings already start around 00:00.
    # ------------------------------------------------------------

    # Downsample from ~5 min to ~15 min.
    cgm = cgm[::3]
    time_seconds = time_seconds[::3]

    # Convert time-of-day sequence to Unix timestamps.
    time_stamp = seconds_to_unix_timestamp(
        time_seconds
    )


    # Clinical information is kept in the output file name,
    # same as in the original preprocessing code.
    a = "_".join(data[i])
    a = a.replace("\"", "")

    print(a)


    # 96 points = 24 h after ~15-min downsampling.
    NUM = int(len(cgm) / 96)

    for j in range(NUM):
        sample = np.asarray(
            cgm[j*96 : (j+1)*96],
            dtype=np.float32
        )

        sample_stamp = np.asarray(
            time_stamp[j*96 : (j+1)*96],
            dtype=np.int64
        )

        file_name = (
            SAVE_PATH
            + a
            + '_'
            + str(j)
            + '.h5'
        )

        print(file_name)

        with h5py.File(file_name, 'w') as f:
            f['data'] = sample
            f['data_stamp'] = sample_stamp
