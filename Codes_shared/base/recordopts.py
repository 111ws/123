#! /usr/bin/env python
# -*- coding=utf-8 -*-
# Common operations for reading and writing information in database record files
# 数据库记录文件信息读写的常用操作
# -------------------------------------------------------------
# read_from_excel()            从*.xls或*.csv记录文件读取文件名等所需信息
# write_to_excel()             将处理后的文件名等信息写入到*.xls文件或*.csv文件
# procfile_w_list()            根据filelist，操作文件
# -------------------------------------------------------------
# Author: SEU-BME-chl
import os
import csv
import copy
import xlrd
import xlwt
import json
import shutil

from .fileopts import get_filedirdict,split_filepath



# 从*.xls或*.csv记录文件读取文件名等所需信息
def read_from_excel(recordfile,tagline_idx=0,datatag_dis=0):
    """
    :param recordfile:         数据库记录文件路径
    :param tagline_idx:        信息头所处行索引（默认为0）
    :param datatag_dis:        数据段起始位到信息头的行间距（默认为0）
    :return datainfos,datatag: 文件名等所需信息，以及相应的信息头
    """
    tag_line_idx = tagline_idx                           # 信息头位于第tagline_idx行（默认为0）
    data_tag_dis = datatag_dis                           # 信息头后第datatag_dis行为数据段起始位（默认为0）
    support_types = ['xls', 'xlsx', 'csv']               # 所支持处理的数据库记录文件类型

    # 检查是否为支持的文件类型
    filesuffix = recordfile.rsplit(sep='.', maxsplit=1)[-1]  # 数据库记录文件文件名后缀
    assert filesuffix in support_types, \
        "The file type *.{} is still not support yet, " \
        "labelfile should be end with .{}".format(filesuffix,' or .'.join(support_types))

    # 读取文件信息
    alldata = []
    # 若为excel *.xls文件
    if filesuffix == 'xls':
        book = xlrd.open_workbook(recordfile, encoding_override="utf-8")
        sheet = book.sheet_by_index(0)  # 指定是第几张表
        alldata = [sheet.row_values(i) for i in range(sheet.nrows)] # 按行读取
    # 若为*.csv文件
    elif filesuffix == 'csv':
        with open(recordfile, encoding='utf-8', errors='ignore') as csvfile:
            csv_reader = csv.reader(csvfile)  # 使用csv.reader读取csvfile中的文件
            alldata = [row for row in csv_reader]
    elif filesuffix == 'xlsx':
        from openpyxl import load_workbook

        wb = load_workbook(recordfile)
        sheets = wb.worksheets  # 获取当前所有的sheet
        # 获取第一张sheet
        sheet = sheets[0]
        # 获取第一行所有数据
        rows = sheet.rows
        # 迭代读取所有的行
        alldata = [[col.value for col in row] for row in rows]

    datatag = copy.deepcopy(alldata[tag_line_idx])
    datainfos = copy.deepcopy(alldata[tag_line_idx+data_tag_dis:])

    return datainfos,datatag


# 将处理后的文件名等信息写入到*.xls文件或*.csv文件
def write_to_excel(datainfos,datatag,recordfile,tagline_idx=0,datatag_dis=0):
    """
    :param datainfos:    文件名等所需信息
    :param datatag:      相应的信息头
    :param recordfile:   记录文件路径
    :param tagline_idx:  信息头所处行索引（默认为0）
    :param datatag_dis:  数据段起始位到信息头的行间距（默认为0）
    :return :
    """
    tag_line_idx = tagline_idx                           # 信息头位于第tagline_idx行（默认为0）
    data_tag_dis = datatag_dis                           # 信息头后第datatag_dis行为数据段起始位（默认为0）
    support_types = ['xls', 'xlsx', 'csv']               # 所支持处理的数据库记录文件类型

    # 检查是否为支持的文件类型
    filesuffix = recordfile.rsplit(sep='.', maxsplit=1)[-1]  # 数据库记录文件文件名后缀
    assert filesuffix in support_types, \
        "The file type *.{} is still not support yet, " \
        "labelfile should be end with .{}".format(filesuffix,' or .'.join(support_types))

    # 写入文件信息
    # 若为excel *.xls文件
    if filesuffix == 'xls':
        workbook = xlwt.Workbook(encoding='utf-8')  # 新建工作簿
        sheet1 = workbook.add_sheet('datainfos')  # 新建sheet
        # 写入信息头
        if data_tag_dis>=1:
            for i in range(len(datatag)):
                sheet1.write(tag_line_idx, i, datatag[i])
        # 写入数据部分
        data_start_line = tag_line_idx+data_tag_dis
        for i in range(len(datainfos)):
            datainfo = datainfos[i]
            for j in range(len(datainfo)):
                sheet1.write(data_start_line+i, j, datainfo[j])
        workbook.save(recordfile)
    elif filesuffix == 'csv':
        with open(recordfile, 'w', encoding='UTF8', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)  # 使用csv.reader读取csvfile中的文件
            # 写入信息头
            if data_tag_dis>=1:
                csv_writer.writerow(datatag)
            # 写入数据部分
            csv_writer.writerows(datainfos)
    elif filesuffix == 'xlsx':
        from openpyxl import Workbook
        # 创建一个Workbook对象
        wb = Workbook()
        # 如果不指定sheet索引和表名，默认在第二张表位置新建表名sheet1
        wb.create_sheet(index=0,title='datainfos')
        # 获取当前活跃的sheet，默认为第一张sheet
        ws = wb.active
        # 写入信息头
        if data_tag_dis >= 1:
            ws.append(datatag)
        # 写入数据部分
        for i in range(len(datainfos)):
            datainfo = datainfos[i]
            ws.append(datainfo)
            
        ### 2023.10.28 更新：OpenXLSX在读写时，多子表存在容易出问题
        del wb['Sheet']

        # 保存工作簿
        wb.save(recordfile)




# 根据filelist，操作文件
def procfile_w_list(rootdir_in,rootdir_out,filelist,opt='none',subdirs_in=[],ignore_strs=None,cover=False):
    """
    :param rootdir_in:   文件输入根目录
    :param rootdir_out:  文件输出根目录
    :param filelist:     待操作文件的参考list
    :param opt:          所进行的操作（默认为复制）
    :param subdirs_in:   子文件夹列表（为空则直接遍历根目录）
    :param ignore_strs:  文件名之间可能存在的差异（待忽略）
    :param cover:        是否覆盖原文件（默认不覆盖）
    :return procfilelist:操作涉及的文件列表
    """
    # 检查输入路径是否存在
    assert os.path.isdir(rootdir_in), "rootdir_in should be a dir!"
    # 检查输入操作是否支持
    assert opt in ['copy','move','del','none'], "opts must in be 'copy', 'move' or 'del'!"
    # 部分时候文件名存在有规律的差异，忽略这种差异
    ignore_dict = dict()
    ignore_list = ['.dcm', '.DCM', '.avi', '.csv', '.xls', '.json',
                   '.dcm.avi', '.DCM.avi', '.dcm.csv', '.DCM.csv',
                   '.npy', '.dcm.npy', '.DCM.npy']
    if isinstance(ignore_strs,str):
        ignore_dict[ignore_strs] = ''
    elif isinstance(ignore_strs,list):
        for ignore_str in ignore_strs:
            ignore_dict[ignore_str] = ''
    elif ignore_strs is None:
        for ignore_str in ignore_list:
            ignore_dict[ignore_str] = ''

    # 处理参考文件名list的命名差异
    ref_filenames = copy.deepcopy(filelist)
    if bool(ignore_dict):
        for key, val in ignore_dict.items():
            ref_filenames = [filename.replace(key, val) for filename in ref_filenames]

    # 获取指定范围内的所有文件
    filedict = dict()
    if not subdirs_in:
        # 若子文件夹列表为空，则直接遍历根目录
        filedict = get_filedirdict(rootdir_in)
    else:
        filedictlist = [get_filedirdict(os.path.join(rootdir_in,subdir_in)) for subdir_in in subdirs_in]
        filedict = copy.deepcopy(filedictlist[0])
        for i in range(1,len(filedictlist)):
            filedict.update(filedictlist[i])

    #
    procfilelist = []
    for subdir_i, file_names in filedict.items():
        count = 0
        count_useful = 0
        count_min = 1  # 定位目标文件，索引默认1开始
        if not ref_filenames:
            break

        print('\n---------------- processing files in {} ----------------'.format(split_filepath(subdir_i,1,1)))
        for file_name in file_names:
            count += 1
            if count < count_min:
                continue
            # 若文件后缀不为*.avi则直接跳过
            filesuffix = '.{}'.format(file_name.rsplit('.',1)[1])
            if filesuffix not in ignore_dict.keys():
                continue

            # 若文件不在record中则直接跳过
            file_name_temp = copy.deepcopy(file_name)
            for key, val in ignore_dict.items():
                file_name_temp = file_name_temp.replace(key, val)
            if file_name_temp not in ref_filenames:
                continue

            # 相关参数设置
            count_useful += 1
            print('processing the useful {}th / total {}th file...'.format(count_useful, count))
            file_path_in = os.path.join(subdir_i, file_name)
            data_idx = ref_filenames.index(file_name_temp)

            # 若文件已存在，则默认直接跳过
            file_path_out = ''
            if opt not in ['del','delete','remove','none']:
                if not os.path.exists(rootdir_out): os.makedirs(rootdir_out)
                file_path_out = os.path.join(rootdir_out, file_name)
                if os.path.exists(os.path.join(file_path_out)) and (not cover):
                    procfilelist.append(file_name)
                    continue

            # 对文件进行相应操作
            try:
                if opt == 'copy':
                    ## shutil.copy2()函数不改变文件属性（创建时间、修改时间等和源文件一样）
                    shutil.copy2(file_path_in, file_path_out)
                    # shutil.copyfile(file_path_in, file_path_out)
                elif opt == 'move':
                    shutil.move(file_path_in, file_path_out)
                elif opt in ['del', 'delete', 'remove']:
                    os.remove(file_path_in)
                procfilelist.append(file_name)
            except Exception as e:
                pass

            # 已处理的样本，将信息从data_files中移除
            ref_filenames.pop(data_idx)

        print('------------ files in {} has been processed ------------'.format(split_filepath(subdir_i, 1, 1)))

    return procfilelist
