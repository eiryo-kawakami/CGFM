#
# Functions.
# Xuyang ZHAO
# Jan 26, 2022
#

import os
import torch
import torch.nn as nn

from sklearn import metrics
# import mne
# import h5py
# import numpy as np
# import matplotlib.pyplot as plt

# from scipy import signal
# from scipy.signal import decimate



def find_all_suffix(path: str, suffix: str, verbose: bool = False) -> list:
    ''' find all files have specific suffix under the path

    :param path: target path
    :param suffix: file suffix. e.g. ".json"/"json"
    :param verbose: whether print the found path
    :return: a list contain all corresponding file path (relative path)
    '''
    result = []
    if not suffix.startswith("."):
        suffix = "." + suffix
    for root, dirs, files in os.walk(path, topdown=False):
        # print(root, dirs, files)
        for file in files:
            if suffix in file:
                file_path = os.path.join(root, file)
                result.append(file_path)
                if verbose:
                    print(file_path)

    return result



def extract_ele(in_list, ext_ele):

    l = in_list.copy()
    for x in l.copy():
        if ext_ele not in x:
            l.remove(x)
    return l



def del_hidden(in_list):
    for x in in_list.copy():
        if x.split('/')[-1][0:2] == '._':
            in_list.remove(x)

    return in_list



def get_index(ch_name, ch_all):
    index = [' ']*len(ch_name)
    
    for i in range(len(ch_name)):
        index[i] = ch_all.index(ch_name[i])

    return index



def unique_keep_order(seq):
    seen = set()
    result = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
