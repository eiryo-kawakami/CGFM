#
# Preproce for Diabetes Data.
# Xuyang ZHAO
# Sep 20, 2025
#

import os
import re
import csv
import h5py
import time
import datetime

import numpy as np
import pandas as pd

from utils import unique_keep_order, find_all_suffix, extract_ele, del_hidden



folder = './S1/'

for filename in os.listdir(folder):
    if " " in filename:  # 判断是否包含空格
        new_name = filename.replace(" ", "_")  # 空格换成 _
        old_path = os.path.join(folder, filename)
        new_path = os.path.join(folder, new_name)
        
        os.rename(old_path, new_path)
        
        print(f"Renamed: {filename} -> {new_name}")



folder = './S1/'
digit_len = 3                # 固定长度，例如转成 3 位数字

for filename in os.listdir(folder):

    # 将所有数字替换为固定长度（用 zfill 补零）
    new_name = re.sub(r"\d+", lambda m: m.group().zfill(digit_len), filename)

    if filename != new_name:
        os.rename(
            os.path.join(folder, filename),
            os.path.join(folder, new_name)
        )

        print(f"{filename} -> {new_name}")

