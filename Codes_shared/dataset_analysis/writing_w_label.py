#! /usr/bin/env python
# -*- coding=utf-8 -*-
# -------------------------------------------------------------
# 将eRisk数据集中2017部分的writings进行处理
# -------------------------------------------------------------
# Author: SEU-BME-chl

import os
import sys
import copy

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))
from base.recordopts import read_from_excel, write_to_excel






if __name__ == '__main__':
    # 设置文件夹路径
    rootdir = '../files/forshow/'
    writings_file = rootdir + 'eRisk2018-writings-per-subject-all.csv'
    labels_file = rootdir + 'eRisk2018-risk-golden-truth-all.csv'
    recordfile_new = rootdir + 'eRisk2018-writings-per-subject-all-w-label.csv'

    filename_idx, writings_idx, label_idx = 0, 1, 1
    datainfos_writings, _ = read_from_excel(recordfile=writings_file, tagline_idx=0, datatag_dis=0)
    datainfos_labels, _ = read_from_excel(recordfile=labels_file, tagline_idx=0, datatag_dis=0)
    filenames_labels = [datainfo[filename_idx].replace(' ', '') for datainfo in datainfos_labels if len(datainfo)>1]

    datainfos_new = []
    for data_i in range(len(datainfos_writings)):
        datainfo = copy.deepcopy(datainfos_writings[data_i])
        filename, writing = datainfo[filename_idx], datainfo[writings_idx]
        filename = filename.replace(' ', '')
        if filename in filenames_labels:
            fileidx_labels = filenames_labels.index(filename)
            label = datainfos_labels[fileidx_labels][label_idx]
        elif len(filename)>1:
            label = '0'
            print('{} not in filenames_labels!'.format(filename))
        else:
            continue
        datainfo_new = [filename, writing, label]
        datainfos_new.append(datainfo_new)

    write_to_excel(datainfos=datainfos_new, datatag=datainfos_new[0], recordfile=recordfile_new,
                   tagline_idx=0, datatag_dis=0)