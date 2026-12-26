#
# Preprocess for Diabetes Data.
# Xuyang ZHAO
# Updated: time-grid completion with max gap = 60 min
#
# Main changes:
# 1. Build a regular 15-minute timestamp grid.
# 2. Missing timestamp positions are inserted and CGM values are linearly interpolated.
# 3. Linear interpolation is allowed only when the gap between two observed timestamps
#    is <= MAX_GAP_MINUTES (= 60 min).
# 4. Gaps > 60 min split the recording into independent continuous segments.
# 5. Only complete 96-point (24 h at 15-min interval) samples are saved.
# 6. data_stamp stores the completed regular 15-minute timestamps.
#

import os
import h5py
import numpy as np
import pandas as pd

from utils import find_all_suffix, del_hidden


# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
PATH_1 = './raw/Shanghai_T1DM/'
PATH_2 = './raw/Shanghai_T2DM/'

FILE_1 = './raw/Shanghai_T1DM_Summary.xlsx'
FILE_2 = './raw/Shanghai_T2DM_Summary.xlsx'

SAVE_PATH = './dataset_h5/'

FREQ_MINUTES = 15
MAX_GAP_MINUTES = 60
POINTS_PER_DAY = 96


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def read_cgm_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.xlsx':
        df = pd.read_excel(path, engine='openpyxl')
    elif ext == '.xls':
        df = pd.read_excel(path, engine='xlrd')
    else:
        raise ValueError('Unsupported file type: {}'.format(path))

    stamp = pd.to_datetime(df.iloc[:, 0], errors='coerce')
    cgm = pd.to_numeric(df.iloc[:, 1], errors='coerce')

    valid_stamp = stamp.notna()
    stamp = stamp[valid_stamp].reset_index(drop=True)
    cgm = cgm[valid_stamp].reset_index(drop=True)

    order = np.argsort(stamp.to_numpy())
    stamp = stamp.iloc[order].reset_index(drop=True)
    cgm = cgm.iloc[order].reset_index(drop=True)

    # If duplicated timestamps exist, keep one timestamp and use the mean CGM value.
    tmp = pd.DataFrame({'stamp': stamp, 'cgm': cgm})
    tmp = tmp.groupby('stamp', as_index=False)['cgm'].mean()

    return tmp['stamp'].reset_index(drop=True), tmp['cgm'].reset_index(drop=True)


def find_first_midnight_like_index(stamp):
    """Find the observed timestamp closest to midnight within the first 24 h."""
    first_time = stamp.iloc[0]
    search_end = first_time + pd.Timedelta(hours=24)
    first_24h_idx = np.where(stamp <= search_end)[0]

    if len(first_24h_idx) == 0:
        return None

    s = stamp.iloc[first_24h_idx]
    seconds_of_day = (
        s.dt.hour.to_numpy() * 3600
        + s.dt.minute.to_numpy() * 60
        + s.dt.second.to_numpy()
    )

    distance_to_midnight = np.minimum(
        seconds_of_day,
        24 * 3600 - seconds_of_day
    )

    start_local_idx = int(np.argmin(distance_to_midnight))
    return int(first_24h_idx[start_local_idx])


def split_by_large_gap(stamp, cgm, max_gap_minutes=60):
    """
    Split observed records whenever the gap between consecutive observed timestamps
    is greater than max_gap_minutes.
    """
    if len(stamp) == 0:
        return []

    gap_min = stamp.diff().dt.total_seconds().div(60.0)
    split_after = np.where(gap_min.to_numpy()[1:] > max_gap_minutes)[0] + 1

    boundaries = [0] + split_after.tolist() + [len(stamp)]
    segments = []

    for a, b in zip(boundaries[:-1], boundaries[1:]):
        seg_stamp = stamp.iloc[a:b].reset_index(drop=True)
        seg_cgm = cgm.iloc[a:b].reset_index(drop=True)
        if len(seg_stamp) > 0:
            segments.append((seg_stamp, seg_cgm))

    return segments


def complete_15min_grid(seg_stamp, seg_cgm, freq_minutes=15):
    """
    Complete missing timestamp positions on a regular 15-min grid and interpolate CGM.

    This function is called only inside a segment where every adjacent observed gap
    is <= MAX_GAP_MINUTES, so interpolation never crosses a >60-min gap.
    """
    if len(seg_stamp) == 0:
        return pd.Series(dtype='datetime64[ns]'), pd.Series(dtype=float), 0

    start = seg_stamp.iloc[0]
    end = seg_stamp.iloc[-1]

    grid = pd.date_range(
        start=start,
        end=end,
        freq='{}min'.format(freq_minutes)
    )

    # Put observed values on the real timestamp axis first.
    s = pd.Series(seg_cgm.to_numpy(dtype=float), index=pd.DatetimeIndex(seg_stamp))
    s = s[~s.index.duplicated(keep='first')].sort_index()

    # Union allows interpolation to use the real observed timestamps even if a timestamp
    # is slightly off the ideal grid.
    full_index = s.index.union(grid).sort_values()
    s_full = s.reindex(full_index)

    # Time-based linear interpolation. Because large gaps were split beforehand,
    # this cannot bridge gaps > MAX_GAP_MINUTES.
    s_full = s_full.interpolate(method='time', limit_direction='both')

    # Keep only the regular 15-min grid.
    s_grid = s_full.reindex(grid)

    # Number of timestamps that were newly created on the regular grid.
    observed_on_grid = pd.Index(grid).isin(pd.Index(seg_stamp))
    inserted_count = int((~observed_on_grid).sum())

    valid = s_grid.notna()
    grid_valid = pd.Series(grid[valid.to_numpy()]).reset_index(drop=True)
    cgm_valid = pd.Series(s_grid[valid].to_numpy(dtype=float)).reset_index(drop=True)

    return grid_valid, cgm_valid, inserted_count


# -----------------------------------------------------------------------------
# File list and labels
# -----------------------------------------------------------------------------
file_1 = find_all_suffix(PATH_1, '.xls')
file_2 = find_all_suffix(PATH_2, '.xls')

file_all = file_1 + file_2
file_all = del_hidden(file_all)
file_all.sort()

print('Number of Files:', len(file_all), end='\n\n')

os.makedirs(SAVE_PATH, exist_ok=True)


df = pd.read_excel(FILE_1, engine='openpyxl')
ID_1 = df.iloc[:, 0].tolist()
COM_1 = df.iloc[:, 10].tolist()
MAC_1 = df.iloc[:, 11].tolist()
MIC_1 = df.iloc[:, 12].tolist()

df = pd.read_excel(FILE_2, engine='openpyxl')
ID_2 = df.iloc[:, 0].tolist()
COM_2 = df.iloc[:, 10].tolist()
MAC_2 = df.iloc[:, 11].tolist()
MIC_2 = df.iloc[:, 12].tolist()

ID = ID_1 + ID_2
COM = COM_1 + COM_2
MAC = MAC_1 + MAC_2
MIC = MIC_1 + MIC_2


Type_NUM_1 = sum(1 for x in ID if str(x).startswith('1'))
Type_NUM_2 = sum(1 for x in ID if str(x).startswith('2'))
print('Type 1:', Type_NUM_1)
print('Type 2:', Type_NUM_2)
print()

COM_NUM_0 = sum(1 for x in COM if x == 'none')
COM_NUM_1 = len(COM) - COM_NUM_0
print('COM 0:', COM_NUM_0)
print('COM 1:', COM_NUM_1)
print()

MAC_NUM_0 = sum(1 for x in MAC if x == 'none')
MAC_NUM_1 = len(MAC) - MAC_NUM_0
print('MAC 0:', MAC_NUM_0)
print('MAC 1:', MAC_NUM_1)
print()

MIC_NUM_0 = sum(1 for x in MIC if x == 'none')
MIC_NUM_1 = len(MIC) - MIC_NUM_0
print('MIC 0:', MIC_NUM_0)
print('MIC 1:', MIC_NUM_1)
print()


# -----------------------------------------------------------------------------
# Main processing
# -----------------------------------------------------------------------------
total_saved = 0
total_inserted = 0
total_large_gaps = 0

for i in range(len(file_all)):
    base_name = os.path.basename(file_all[i]).split('.')[0]
    print(str(i + 1).zfill(3), base_name, end=' ')

    if base_name != str(ID[i]):
        print('ERROR')
        print(str(i + 1).zfill(3), ID[i], base_name)

    stamp, cgm = read_cgm_file(file_all[i])

    if len(stamp) < 2:
        print('Not enough valid timestamped CGM data:', len(stamp))
        continue

    # Find the first observed point nearest to midnight, as in the previous script.
    start_idx = find_first_midnight_like_index(stamp)
    if start_idx is None:
        print('Cannot find starting timestamp')
        continue

    stamp = stamp.iloc[start_idx:].reset_index(drop=True)
    cgm = cgm.iloc[start_idx:].reset_index(drop=True)

    print(
        'Start:', stamp.iloc[0].strftime('%Y-%m-%d %H:%M:%S'),
        'Raw length:', len(cgm),
        end=' '
    )

    # Labels
    if str(ID[i]).startswith('1'):
        flag_td = 0
    elif str(ID[i]).startswith('2'):
        flag_td = 1
    else:
        print('Error: unknown diabetes type')
        continue

    flag_com = 0 if COM[i] == 'none' else 1
    flag_mac = 0 if MAC[i] == 'none' else 1
    flag_mic = 0 if MIC[i] == 'none' else 1

    # Split first, so interpolation never crosses a gap > 60 min.
    segments = split_by_large_gap(
        stamp,
        cgm,
        max_gap_minutes=MAX_GAP_MINUTES
    )

    n_large_gaps = max(0, len(segments) - 1)
    total_large_gaps += n_large_gaps

    file_sample_index = 0
    inserted_this_file = 0
    saved_this_file = 0

    for seg_stamp, seg_cgm in segments:
        completed_stamp, completed_cgm, inserted_count = complete_15min_grid(
            seg_stamp,
            seg_cgm,
            freq_minutes=FREQ_MINUTES
        )

        inserted_this_file += inserted_count
        total_inserted += inserted_count

        # Only complete continuous 24-h samples are used.
        num_samples = len(completed_cgm) // POINTS_PER_DAY

        for j in range(num_samples):
            a = j * POINTS_PER_DAY
            b = (j + 1) * POINTS_PER_DAY

            sample = np.asarray(
                completed_cgm.iloc[a:b],
                dtype=np.float32
            )

            sample_stamp_dt = completed_stamp.iloc[a:b]

            # Final safety check: exactly 15-min spacing and 96 points.
            diffs = sample_stamp_dt.diff().dropna().dt.total_seconds().div(60.0)
            if len(sample) != POINTS_PER_DAY or not np.allclose(diffs.to_numpy(), FREQ_MINUTES):
                print('\nSkip non-continuous candidate sample in', base_name)
                continue

            sample_stamp = np.array(
                [int(x.to_pydatetime().timestamp()) for x in sample_stamp_dt],
                dtype=np.int64
            )

            file_name = (
                SAVE_PATH
                + base_name
                + '_(' + str(file_sample_index) + ')_'
                + str(flag_td) + '_'
                + str(flag_com) + '_'
                + str(flag_mac) + '_'
                + str(flag_mic) + '.h5'
            )

            with h5py.File(file_name, 'w') as f:
                f['data'] = sample
                f['data_stamp'] = sample_stamp

            file_sample_index += 1
            saved_this_file += 1
            total_saved += 1

    print(
        '| segments:', len(segments),
        '| >60min gaps:', n_large_gaps,
        '| inserted 15-min points:', inserted_this_file,
        '| saved:', saved_this_file
    )


print('\n========================================')
print('Preprocessing completed.')
print('15-min grid interval      :', FREQ_MINUTES, 'min')
print('Maximum interpolated gap  :', MAX_GAP_MINUTES, 'min')
print('Total inserted time points:', total_inserted)
print('Total >60-min gap splits  :', total_large_gaps)
print('Total saved 96-point H5   :', total_saved)
print('Save path                 :', SAVE_PATH)
print('========================================')
