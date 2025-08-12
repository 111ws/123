#! /usr/bin/env python
# -*- coding=utf-8 -*-
# Some basic operations related to files
# 文件相关的常用操作
# -------------------------------------------------------------
# split_filename()       获取文件名指定级数下的信息（与传入分隔字符与连接字符有关）
# split_filepath()       获取完整路径指定目录级数下的“文件名”
# get_filepaths()        获取根目录下各文件及文件完整路径(path+filename)
# get_filedirdict()      获取根目录下各子文件夹内的文件情况 {子文件夹：文件夹内的文件名}
# procfile_w_listordir() 根据filelist或rootdir_in，操作文件（包含复制、移动、删除）
# --------------------------------------
# proc_ignore_strs()     忽略文件名存在的有规律的差异
# paths_or_dir_awithb()  对比路径列表/目录a与b之间的关系
# -------------------------------------------------------------
# Author: SEU-BME-chl,SEU-BME-zzy
import os
import re
import copy
import shutil



# 获取文件名指定级数下的信息（与传入分隔字符与连接字符有关）
# split_filename('USM.A.B.C.DCM.avi',2,4,'.','-') = 'B-C-DCM'
def split_filename(instring, level_s, level_e, splitchar='', linkchar=''):
    """
    :param instring:   输入的文件名或文件路径（*.xxx）
    :param level_s:    截取的起始级（从后往前数,'xxx'为第1级）
    :param level_e:    截取的终止级（从后往前数）
    :param splitchar:  分隔字符
    :param linkchar:   连接字符，将各元素连接起来，此时返回字符串
    :return:           文件指定级数范围的信息（返回元素为字符串的list或字符串（linkchar）非空）
    """
    # 检查传入参数
    assert splitchar is not None, "splitchar不能为空!"
    assert level_e >= level_s, "level_e >= level_s!"
    assert level_s and level_e, "level_s与level_e不能为空！"
    assert not (isinstance(instring,list) and len(instring)>1), "请检查instring！"
    # 当传入元素为列表时，取列表第1项的字符串
    instr = copy.deepcopy(instring)
    str_temp = instr[0] if isinstance(instring,list) else instr
    str_split = re.sub(re.compile('\\\\'),'/',str_temp)
    assert level_e <= len(str_split.rsplit(
        splitchar, maxsplit=level_e)), "split级数应不高于文件中分隔字符个数！"
    # 以分隔字符划分文件名
    str_split = str_split.rsplit(sep=splitchar, maxsplit=level_s-1)[0].rsplit(splitchar, level_e)
    str_temp = copy.deepcopy(str_split[-1-(level_e-level_s):])
    # 以连接字符连接各元素
    restr = linkchar.join(str_temp) if linkchar else str_temp

    return restr


# 获取完整路径指定目录级数下的“文件名”
# split_filepath('D:/A/B/M/N',1,3) = 'B/M/N'
def split_filepath(instring, level_s, level_e, linkchar='/', splice=True):
    """
    :param instring:  输入的字符串（完整路径（包括文件名））
    :param level_s:   截取的起始级（从后往前数）
    :param level_e:   截取的终止级（从后往前数）
    :param splice:    是否使用'/'将各级路径拼接起来
    :return:          完整路径指定目录级数下的信息（字符串格式）
    """
    # 检查传入参数
    instring_new = instring[:-1] if (instring.endswith('/') or instring.endswith('\\\\')) else instring
    linkchar_new = linkchar if splice else ''
    # 路径以'/'划分
    restr = split_filename(instring_new, level_s, level_e, splitchar='/', linkchar=linkchar_new)

    return restr


# 获取根目录下各文件名及文件完整路径(path+filename)
def get_filepaths(indir, prefix='', suffix='', size_range=[], onlypath=False):
    """
    :param indir:       文件根目录
    :param prefix:      文件前缀（如"CT."），默认不指定
    :param suffix:      文件后缀（如"*.dcm"），默认不指定
    :param size_range:  指定文件尺寸（[min,max]单位bytes）
    :param onlypath:    返回时仅返回根目录下各文件完整路径
    :return:            根目录下指定后缀类型文件的各文件及文件完整路径（list类型）
    """
    # 检查传入参数
    assert len(size_range)==0 or len(size_range)==2, "len(size_range) = 0 or 2!"
    assert (not suffix) or type(suffix)==str or type(suffix)==list, "suffix should be None, str or list!"
    refilenames = []   #存放各文件名
    refiledirs = []    #存放各文件路径
    refilepaths = []   #存放各文件完整路径(path+filename)
    rootdir = copy.deepcopy(indir)
    for root_dirs, file_dirs, filenames in os.walk(rootdir):
        for filename in filenames:
            # 非指定文件类型则跳过
            if suffix:
                if (type(suffix)==str) and (not filename.endswith(suffix)):
                    continue
                if type(suffix)==list:
                    str_temp = '.{}'.format(filename.rsplit(sep='.', maxsplit=1)[-1])
                    if not ((str_temp in suffix) or (str_temp[1:] in suffix)):
                        continue
            if prefix and (not filename.startswith(prefix)):
                continue
            # 非指定文件尺寸则跳过
            if len(size_range) > 0:
                file_size = os.path.getsize(os.path.join(root_dirs,filename))
                if ((file_size<size_range[0]) or (file_size>size_range[1])):
                    continue
            refilepaths.append(os.path.join(root_dirs,filename))
            refiledirs.append(os.path.join(root_dirs))
            refilenames.append(os.path.join(filename))

    if not onlypath:
        return refilepaths,refiledirs,refilenames
    else:
        return refilepaths


# 获取根目录下各子文件夹内的文件情况
def get_filedirdict(indir, prefix='', suffix='', size_range=[]):
    """
    :param indir:       文件根目录
    :param prefix:      文件前缀（如"CT."），默认不指定
    :param suffix:      文件后缀（如"*.dcm"），默认不指定
    :param size_range:  指定文件尺寸（[min,max]单位bytes）
    :return:            key对应目录（文件夹）名，value为文件夹内的文件名构成的字典
    """
    # 根目录下各文件及文件完整路径
    _,filedirs,filenames = get_filepaths(indir,prefix,suffix,size_range)
    # key对应目录（文件夹）名，value为文件夹内的文件名构成的字典
    filedirdict = dict()
    for i in range(len(filedirs)):
        filedir = filedirs[i]
        if filedir not in filedirdict.keys():
            filedirdict[filedir] = []
        filedirdict[filedir].append(filenames[i])

    return filedirdict


# 根据filelist或rootdir_in，操作文件（包含复制、移动、删除）:
#   filelist为空时，对rootdir_in/subdirs_in内的所有文件进行操作
#   filelist只包含文件名时，对rootdir_in/subdirs_in内与filelist匹配的文件进行操作
#   filelist包含文件完整路径时，对filelist内的所有文件进行操作
def procfile_w_listordir(rootdir_in='_', rootdir_out='_', filelist=[], opt='none', subdirs_in=[],ignore_strs=None,cover=False):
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
    # 检查输入操作是否支持
    assert opt in ['copy', 'move', 'del', 'none'], "opts must in be 'copy', 'move' or 'del'!"

    # 检查输入的filelist是完整路径，还是只包含文件名
    pathcomplete_flag = _check_path_complete(filelist)

    # 检查输入输出路径
    # filelist为空/只包含文件名，则要求rootdir_in is dir；否则rootdir_in is not dir
    if pathcomplete_flag in [-1, 0]:
        if not os.path.isdir(rootdir_in):
            print("rootdir_in should be a dir when includedir_flag in [-1, 0]!")
            return -1
    else:
        if os.path.isdir(rootdir_in):
            print("{} should not be a dir when includedir_flag==1!".format(rootdir_in))
            return -1

    # 获取指定范围内的所有文件
    filedict = dict()
    if pathcomplete_flag in [-1, 0]:
        # 若filelist为空/只包含文件名，则以rootdir_in作为文件基准
        if not subdirs_in:
            # 若子文件夹列表为空，则直接遍历根目录
            filedict = get_filedirdict(rootdir_in)
        else:
            filedictlist = [get_filedirdict(os.path.join(rootdir_in,subdir_in)) for subdir_in in subdirs_in]
            filedict = copy.deepcopy(filedictlist[0])
            for i in range(1, len(filedictlist)):
                filedict.update(filedictlist[i])
    else:
        # 若filelist包含完整路径，则以filelist作为文件基准
        for filepath in filelist:
            subdir = re.sub(re.compile('\\\\'), '/', copy.deepcopy(filepath))
            subdir = subdir.rsplit('/',maxsplit=1)[0]
            if subdir not in filedict.keys():
                filedict[subdir] = []
            filedict[subdir].append(os.path.basename(filepath))

    # 处理参考文件名list的命名差异
    ref_filenames = []
    if pathcomplete_flag==0:
        ref_filenames = copy.deepcopy(filelist)
    elif pathcomplete_flag==1:
        ref_filenames = [os.path.basename(filename) for filename in filelist]
    elif pathcomplete_flag==-1:
        for subdir, file_names in filedict.items():
            ref_filenames += copy.deepcopy(file_names)
    # 部分时候文件名存在有规律的差异，忽略这种差异
    ref_filenames,ignore_dict = proc_ignore_strs(filenames_in=ref_filenames,ignore_strs=ignore_strs,return_dict=True)

    # 基于ref_filenames处理filedict内文件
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
                    # shutil.copyfile(file_path_in, file_path_out)
                    ## shutil.copy2()函数不改变文件属性（创建时间、修改时间等和源文件一样）
                    shutil.copy2(file_path_in, file_path_out)
                elif opt == 'move':
                    shutil.move(file_path_in, file_path_out)
                elif opt in ['del', 'delete', 'remove']:
                    try:
                        os.remove(file_path_in)
                        print('{} removed successfully.'.format(file_name))
                    except Exception as e:
                        print('{} removed unsuccessfully.'.format(file_name))
                        pass
                procfilelist.append(file_name)
            except Exception as e:
                pass

            # 已处理的样本，将信息从data_files中移除
            ref_filenames.pop(data_idx)

        print('------------ files in {} has been processed ------------'.format(split_filepath(subdir_i, 1, 1)))

    return procfilelist


###############################################################################
# Helper Functions
###############################################################################
# 检查list内是否为完整的路径（-1: 空； 0: 只包含文件名的list； 1： 包含完整路径的list）
def _check_path_complete(filelist):
    assert isinstance(filelist, list), "filelist must be a list!"
    pathcomplete_flag = -1
    if filelist:
        filename = copy.deepcopy(filelist[0])
        filename = re.sub(re.compile('\\\\'), '/', filename)
        if len(filename.split('/')) > 1:
            pathcomplete_flag = 1
        else:
            pathcomplete_flag = 0

    return pathcomplete_flag


# 忽略文件名存在的有规律的差异
def proc_ignore_strs(filenames_in,ignore_strs=None,return_dict=False):
    # 检查输入
    assert filenames_in and isinstance(filenames_in,list), "filenames_in must be a unempty list!"

    # ignore_strs组成dict
    ignore_dict = dict()
    ignore_list = ['.dcm', '.DCM', '.avi', '.csv', '.xls', '.json', '.txt', '.npy',
                   '.dcm.avi', '.DCM.avi', '.dcm.csv', '.DCM.csv', '.dcm.npy', '.DCM.npy']
    if isinstance(ignore_strs, str):
        ignore_dict[ignore_strs] = ''
    elif isinstance(ignore_strs, list):
        for ignore_str in ignore_strs:
            ignore_dict[ignore_str] = ''
    elif ignore_strs is None:
        for ignore_str in ignore_list:
            ignore_dict[ignore_str] = ''
    else:
        raise Exception("ignore_strs must be str or list or None!")

    # 替换ignore_strs的filenames list
    filenames_out = copy.deepcopy(filenames_in)
    for key, val in ignore_dict.items():
        filenames_out = [filename.replace(key, val) for filename in filenames_out]

    if return_dict:
        return filenames_out,ignore_dict
    else:
        return filenames_out


# 对比路径列表/目录a与b之间的关系
def paths_or_dir_awithb(paths_a, paths_b, fileflag='same', ignore_strs=None, suffix=['','']):
    # 检查输入并初始化
    assert isinstance(paths_a, list) or os.path.isdir(paths_a), "paths_a must be a list or dir"
    assert isinstance(paths_b, list) or os.path.isdir(paths_b), "paths_b must be a list or dir"
    assert fileflag in ['same','or','adiffb','bdiffa'], "fileflag must in be 'same','or','adiffb' or 'bdiffa'!"
    file_paths_a = copy.deepcopy(paths_a) if isinstance(paths_a, list) else \
        get_filepaths(paths_a, suffix=suffix[0], onlypath=True)
    file_paths_b = copy.deepcopy(paths_b) if isinstance(paths_b, list) else \
        get_filepaths(paths_b, suffix=suffix[1], onlypath=True)
    filenames_a = [os.path.basename(file_path_a) for file_path_a in file_paths_a]
    filenames_b = [os.path.basename(file_path_b) for file_path_b in file_paths_b]

    # 部分时候文件名存在有规律的差异，忽略这种差异
    filenames_a = proc_ignore_strs(filenames_in=filenames_a, ignore_strs=ignore_strs, return_dict=False)
    filenames_b = proc_ignore_strs(filenames_in=filenames_b, ignore_strs=ignore_strs, return_dict=False)

    # 获取相应的文件列表
    file_list = []
    if fileflag == 'same':
        # 取交集
        same_list = list(set(filenames_a).intersection(set(filenames_b)))
        for file_i in same_list:
            file_idx = filenames_a.index(file_i)
            file_list.append(file_paths_a[file_idx])
    elif fileflag == 'or':
        # 取并集
        same_list = list(set(filenames_a).union(set(filenames_b)))
        for file_i in same_list:
            if file_i in filenames_a:
                file_idx = filenames_a.index(file_i)
                file_list.append(file_paths_a[file_idx])
            else:
                file_idx = filenames_b.index(file_i)
                file_list.append(file_paths_b[file_idx])
    elif fileflag == 'adiffb':
        # 获取a有而b没有的
        diff_list = list(set(filenames_a).difference(set(filenames_b)))
        for file_i in diff_list:
            file_idx = filenames_a.index(file_i)
            file_list.append(file_paths_a[file_idx])
    elif fileflag == 'bdiffa':
        # 获取b有而a没有的
        diff_list = list(set(filenames_b).difference(set(filenames_a)))
        for file_i in diff_list:
            file_idx = filenames_b.index(file_i)
            file_list.append(file_paths_b[file_idx])

    return file_list



