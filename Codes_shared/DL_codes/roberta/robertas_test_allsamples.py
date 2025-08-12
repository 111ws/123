import os
import sys
import copy
import math
import torch
import random
import itertools
import numpy as np
import pandas as pd
import torch.nn as nn
import seaborn as sns
import matplotlib.pylab as plt
import torch.nn.functional as F
from tqdm import tqdm
from itertools import cycle
from pandas.core.frame import DataFrame
from sklearn.metrics import roc_curve, auc
from statannotations.Annotator import Annotator
from scipy.stats import f_oneway, wilcoxon
from mpl_toolkits.axes_grid1.inset_locator import inset_axes,mark_inset
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import fdrcorrection
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModel, AutoConfig
from transformers import get_linear_schedule_with_warmup

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))
from base.recordopts import read_from_excel, write_to_excel



# 全局变量
config = {
    'bert_path': '../roberta-pretrained',
    'dataset_path': '../../files',
    'saved_model': './saved_models/mymodel_epoch19.pth',  # 权重文件保存路径
    'emb_dim': 768,                               # roberta-base预训练模型默认的emb_dim为768
    'n_class': 2,
    'batch_train': 8,
    'batch_test': 32,
    'num_workers': 12,
    'epoch': 20,
    'lr': 1e-5,
    'max_grad_norm': 10
}

roberta_tokenizer = AutoTokenizer.from_pretrained(config['bert_path'])


'''数据生成器'''
class eRisk_loader(Dataset):
    def __init__(self, samples):
        sample_label_pairs = copy.deepcopy(samples)

        self.dialogs = []
        self.labelSet = set()
        self.labeldict = {0: 0, '0': 0,  1: 1, '1': 1,}
        self.context_maxlen = 512

        for sample_label in sample_label_pairs:
            id, context, label = sample_label[0], sample_label[1], sample_label[-1]
            # 截取过长的文本(xlm-roberta-base预训练模型默认的emb_dim为768)
            if len(context)>self.context_maxlen:
                context = context[:self.context_maxlen]
            self.dialogs.append([id, context, self.labeldict[label]])
            self.labelSet.add(self.labeldict[label])

        self.labelList = sorted(self.labelSet)

    def __len__(self):
        return len(self.dialogs)

    def __getitem__(self, idx):
        return self.dialogs[idx], self.labelList, self.labeldict, idx


class ft_model(nn.Module):
    def __init__(self):
        super(ft_model, self).__init__()
        self.context_model = AutoModel.from_pretrained(config['bert_path'])
        self.classifier = nn.Sequential(
            nn.Linear(config['emb_dim'], 256),
            nn.ReLU(),
            nn.Linear(256, config['n_class'])
        )

    def forward(self, batch_input_tokens):
        batch_context_output = self.context_model(batch_input_tokens).last_hidden_state[:, 0, :]
        logits = self.classifier(batch_context_output)
        return logits


def encode_right_truncated(text, tokenizer, max_length=511):
    '''
    完成分词工作
    :return:
    '''
    tokenized = tokenizer.tokenize(text)
    truncated = tokenized[-max_length:]
    ids = tokenizer.convert_tokens_to_ids(truncated)

    return [tokenizer.cls_token_id] + ids


def padding(ids_list, tokenizer):
    max_len = 0
    for ids in ids_list:
        if len(ids) > max_len:
            max_len = len(ids)

    pad_ids = []
    for ids in ids_list:
        pad_len = max_len - len(ids)
        add_ids = [tokenizer.pad_token_id for _ in range(pad_len)]

        pad_ids.append(ids + add_ids)

    return torch.tensor(pad_ids)


def make_batch_roberta(sessions):
    '''
    collate_fn
    :return:
    '''
    batch_ids, batch_input, batch_labels, batch_idxs = [], [], [], []
    for session in sessions:
        data = session[0]
        label_list = session[1]
        idx = session[-1]

        id, context, label = data[0], data[1], data[2]

        concat_string = context.strip()
        batch_input.append(encode_right_truncated(concat_string, roberta_tokenizer))

        if len(label_list) > 3:
            label_ind = label_list.index(label)
        else:
            label_ind = label_list.index(label)
        batch_labels.append(label_ind)

        batch_ids.append(int(id))
        batch_idxs.append(int(idx))

    batch_input_tokens = padding(batch_input, roberta_tokenizer)
    batch_labels = torch.tensor(batch_labels)

    return batch_ids, batch_input_tokens, batch_labels, batch_idxs


def CELoss(pred_outs, labels):
    """
        pred_outs: [batch, clsNum]
        labels: [batch]
    """
    loss = nn.CrossEntropyLoss()
    loss_val = loss(pred_outs, labels)
    return loss_val


def _CalACC(model, dataloader):
    model.eval()
    id_list = []
    label_list = []
    pred_list = []
    logits_list = []

    # label arragne
    with torch.no_grad():
        for i_batch, data in tqdm(enumerate(dataloader), desc='testing is on...'):
            # Prediction
            batch_ids, batch_input_tokens, batch_labels, batch_idxs = data
            batch_input_tokens, batch_labels = batch_input_tokens.cuda(), batch_labels.cuda()

            pred_logits = model(batch_input_tokens)  # (Batch, clsNum)

            # Calculation
            pred_label = pred_logits.argmax(1).cpu().numpy()
            true_label = batch_labels.cpu().numpy()
            logits = F.softmax(pred_logits, dim=1).cpu().numpy()

            id_list += np.array(batch_ids).tolist()
            label_list += true_label.tolist()
            pred_list += pred_label.tolist()
            logits_list += logits.tolist()

    return id_list, label_list, pred_list, logits_list


def _CalACC_w_errorlist(model, dataloader):
    model.eval()
    correct = 0
    label_list = []
    pred_list = []
    logits_list = []

    error_idxs = []

    # label arragne
    with torch.no_grad():
        for i_batch, data in tqdm(enumerate(dataloader), desc='testing is on...'):
            # Prediction
            batch_ids, batch_input_tokens, batch_labels, batch_idxs = data
            batch_input_tokens, batch_labels = batch_input_tokens.cuda(), batch_labels.cuda()

            pred_logits = model(batch_input_tokens)  # (Batch, clsNum)

            # Calculation
            pred_label = pred_logits.argmax(1).cpu().numpy()
            true_label = batch_labels.cpu().numpy()
            logits = F.softmax(pred_logits, dim=1).cpu().numpy()

            error_samples = pred_label!=true_label

            error_idx = np.array(batch_idxs)[pred_label != true_label]
            error_idxs += error_idx.tolist()

            label_list += true_label[error_samples].tolist()
            pred_list += pred_label[error_samples].tolist()
            logits_list += logits[error_samples].tolist()

    return pred_list, label_list, logits_list, error_idxs



def get_roc_method(all_method_datas, method='method', n_classes=2, task='val'):
    # 计算每一类的ROC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    str2intidx, int2stridx = str2idx_v2(method=method)
    count_folds = ['All-w-Balance', 'All-wo-Balance', ]
    chosed_i = [str2intidx[count_fold] for count_fold in count_folds]
    show_folds = {'All-w-Balance':   'All-w-Balance ',
                'All-wo-Balance':  'All-wo-Balance',}
    for fold_name, fold_data in all_method_datas.items():
        y_label, y_score = fold_data['labels'], fold_data['probs']

        # micro（方法二）
        fpr[fold_name], tpr[fold_name], _ = roc_curve(y_label.ravel(), y_score.ravel())
        roc_auc[fold_name] = auc(fpr[fold_name], tpr[fold_name])

    # Plot all ROC curves
    lw = 1.25
    colors = cycle(['#1f77b4', '#ff7f0e', '#2ca02c',
                    '#d62728', '#9467bd', '#8c564b',
                    '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', ])
    plt.figure()

    fig, ax = plt.subplots()

    colors_uesed = []
    for i, color in zip(chosed_i, colors):
        fold_name = int2stridx[i]
        acc = roc_auc[fold_name]
        y_label, y_score = all_method_datas[fold_name]['labels'], all_method_datas[fold_name]['probs']
        sample_num = len(y_label)
        interval = 1.96 * math.sqrt((acc * (1 - acc)) / sample_num)  # 1.96(95% CI)
        plt.plot(fpr[fold_name], tpr[fold_name], color=color, lw=lw,
                 label='{} (AUC = {:.4f}, 95% CI: {:.4f}-{:.4f})'
                       ''.format(show_folds[fold_name], acc, acc - interval, min(1.0, acc + interval)))
        print('(AUC = {:.4f}, 95% CI: {:.3f}-{:.3f})'.format(acc, acc - interval, min(1.0, acc + interval)))
        colors_uesed.append(color)

    plt.plot([0, 1], [0, 1], 'k--', lw=max(1, lw - 1))
    plt.xlim([0.0, 1.0])
    # plt.ylim([0.0, 1.05])

    # axins = ax.inset_axes((0.2, 0.35, 0.75, 0.45)) # （x0, y0, width, height）
    # axins.set_xlim(0.025, 0.275)
    # axins.set_ylim(0.85, 1.00)
    # mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec='r', lw=0.5)
    # for i, color in zip(chosed_i, colors_uesed):
    #     fold_name = int2stridx[i]
    #     axins.plot(fpr[fold_name], tpr[fold_name], color=color, lw=lw,)

    plt.title('ROC for each method in eRisk'.format(method), fontsize=14)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.legend(loc="lower right")
    plt.savefig("./imgs/ROC/{}-{}-pos.jpg".format(method, task), dpi=300)
    plt.show()



###############################################################################
# Helper Functions
###############################################################################
'''根据设定参数划分数据集(train,val,test)'''
def split_dataset(recordfile, datatag_text='Processed_Text', datatag_label='Label',):
    """
    :param recordfile: 数据集csv文档路径
    :return: train,val,test文件列表
    """
    # 读取 CSV 文件
    df = pd.read_csv(recordfile)

    text_strs = df[datatag_text].fillna('').values.tolist()
    label_strs = df[datatag_label].fillna('').values.tolist()

    # 按类别整合样本
    samples_all = []
    for idx in range(len(label_strs)):
        text_str = text_strs[idx]
        label_str = label_strs[idx]

        sample = [idx, text_str, label_str]
        samples_all.append(sample)

    return {'test': samples_all}


def _convert_pvalue_to_asterisks(pvalue):
    if 0.01 <= pvalue < 0.05:
        return "{:.3f}".format(pvalue)
    elif pvalue < 0.05:
        return "----*----"
    return "ns"


def _array2pvalue(aFD_array, order, savedir, savefig=True):
    level = 2
    x = "Methods"
    y = "Absolute value of classification error"
    aFD_data = []
    method_data = []
    for aFD_i in range(len(aFD_array)):
        aFD_data += aFD_array[aFD_i]
        method_data += [order[aFD_i] for i in range(len(aFD_array[aFD_i]))]

    data_dict = {x: method_data, y: aFD_data}
    data = DataFrame(data_dict)
    pairs = list(itertools.combinations(order, level))

    # 直接调用statannotations，包含t-test_welch, t-test_inst, t-test_welch
    fig, axs = plt.subplots(figsize=(7, 5), dpi=300, facecolor="w")
    ax = sns.boxplot(data=data, x=x, y=y, order=order, ax=axs)
    annotator = Annotator(ax, pairs, data=data, x=x, y=y, order=order)
    annotator.configure(test='Wilcoxon', text_format='star', line_height=0.03, line_width=1)
    annotator.apply_and_annotate()

    # ##### 使用scipy.stats.f_oneway与Tukey
    # # 先使用one-way ANOVA分析整体样本均值是否一致
    # temp = f_oneway(*tuple(aFD_array))
    # if temp.pvalue > 0.05:
    #     print(temp)
    # # 再使用Tukey测试
    # tukeyhsd = pairwise_tukeyhsd(endog=data[y],groups=data[x], alpha=0.05)
    # print(tukeyhsd)
    #
    # fig, axs = plt.subplots(figsize=(6, 5), dpi=300, facecolor="w")
    # ax = sns.boxplot(data=data, x=x, y=y, order=order, ax=axs, width=.5, )
    # annotator = Annotator(ax, pairs, data=data, x=x, y=y, order=order)
    #
    # # 使用Benjamini-Hochbergt’s adjustment校正p-value
    # pvalues = tukeyhsd.pvalues.tolist()
    # flags, new_pval = fdrcorrection(pvalues, alpha=0.05, method='poscorr', is_sorted=False)
    #
    # # annotator.set_pvalues(pvalues=tukeyhsd.pvalues, num_comparisons='auto')
    # # annotator.set_custom_annotations([_convert_pvalue_to_asterisks(i) for i in tukeyhsd.pvalues.tolist()])
    # annotator.set_custom_annotations([_convert_pvalue_to_asterisks(i) for i in new_pval])
    # # 隐藏0.05以下的
    # annotator.annotate()

    if savefig:
        if not os.path.exists(savedir): os.makedirs(savedir)
        ax.tick_params(which='major', direction='in', length=2, width=1., labelsize=7, bottom=False)
        for spine in ["top", "left", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_linewidth(1)
        ax.grid(axis='y', ls='--', c='gray')
        ax.set_axisbelow(True)
        # plt.show()
        plt.plot()
        plt.savefig('{}/test.jpg'.format(savedir), bbox_inches='tight',dpi=300)
        plt.clf()


def str2idx_v2(method='method'):
    # 建立类别名与数字之间的index map
    classstrs = ['All-wo-Balance', 'All-w-Balance', ] if method=='method' else ['0', '1']
    str2intidx = dict()
    int2stridx = dict()
    for i in range(len(classstrs)):
        classstr = classstrs[i]
        str2intidx[classstr] = i
        int2stridx[i] = classstr

    return str2intidx,int2stridx


def str2idx():
    # 建立类别名与数字之间的index map
    classstrs = ['0', '1']
    str2intidx = dict()
    int2stridx = dict()
    for i in range(len(classstrs)):
        classstr = classstrs[i]
        str2intidx[classstr] = i
        int2stridx[i] = classstr

    return str2intidx,int2stridx


def label_and_prob_convert(datainfos, n_classes=2, label_idx=0, prob_idx=1, ):

    true_labels = [datainfo[label_idx] for datainfo in datainfos]
    predict_probs = [datainfo[prob_idx] for datainfo in datainfos]

    labels = []
    str2intidx, int2stridx = str2idx()
    for true_label in true_labels:
        label = [0,]*n_classes
        label[str2intidx[true_label]] = 1
        labels.append(label)
    labels = np.array(labels)

    probs = []
    for predict_prob in predict_probs:
        prob = []
        prob_str = predict_prob.split(',')
        for pr in prob_str:
            if pr.endswith(']'):
                pr=pr[:-1]
            if pr.startswith('['):
                pr=pr[1:]
            prob.append(float(pr))
        probs.append(prob)
    probs = np.array(probs)

    return labels, probs




if __name__ == '__main__':

    ######################################## 利用模型进行预测 ########################################
    torch.cuda.empty_cache()
    make_batch = make_batch_roberta

    recordfile_test = config['dataset_path'] + '/original_data_eRisk2019-len512.csv'
    dataset_test = split_dataset(recordfile_test, datatag_text='Processed_Text', datatag_label='Label',)

    # 先text+emo+sentiment，后俩text+emo与text+sentiment
    seeds = [0]
    config_saved_models = ['./saved_models/roberta-base/mymodel.pth',]

    for task_i in range(len(seeds)):
        samples_test = copy.deepcopy(dataset_test['test'])
        samples_test_len = len(samples_test)
        config['saved_model'] = config_saved_models[task_i]

        test_dataset = eRisk_loader(samples_test)
        test_dataloader = DataLoader(test_dataset, batch_size=config['batch_test'], shuffle=False,
                                    num_workers=config['num_workers'], collate_fn=make_batch)

        model = ft_model()
        state_dict = torch.load(config['saved_model'])
        model.load_state_dict(state_dict['model_state_dict'])
        model = model.cuda()
        model.eval()

        test_id_list, test_label_list, test_pred_list, test_logits_list = _CalACC(model, test_dataloader)


        # dialogs = copy.deepcopy(test_dataloader.dataset.dialogs)
        # error_dialogs = []
        # for i in range(len(test_error_idxs)):
        #     idx = test_error_idxs[i]
        #     context = dialogs[idx][0]
        #     label = test_label_list[i]
        #     pred = test_pred_list[i]
        #     logits = test_logits_list[i]
        #     error_dialog = [idx, context, label, pred, logits]
        #     error_dialogs.append(error_dialog)
        #
        # datatag_logits = ['idx', 'context', 'label', 'pred', 'logits']
        # recordfile = './logits_lists-error_dialogs.csv'
        # write_to_excel(datainfos=error_dialogs,
        #                datatag=datatag_logits,
        #                recordfile=recordfile,
        #                tagline_idx=0,
        #                datatag_dis=1)

        datainfos = list(map(list, zip(test_id_list, test_label_list, test_pred_list, test_logits_list)))
        datatag_logits = ['idx', 'label', 'pred', 'logits']
        recordfile = './logits_lists.csv'
        write_to_excel(datainfos=datainfos,
                       datatag=datatag_logits,
                       recordfile=recordfile,
                       tagline_idx=0,
                       datatag_dis=1)
    ######################################################################################################


    # ################################## 显著性验证与绘制图像 ##################################
    # recordfile = './error_lists.xlsx'
    # datainfos, datatag = read_from_excel(recordfile=recordfile, tagline_idx=0, datatag_dis=1)
    #
    # order = datatag
    # aFD_array = [[] for j in range(len(order))]
    # for i in range(len(datainfos)):
    #     for j in range(len(order)):
    #         aFD_array[j].append(datainfos[i][j])
    #
    # pltsavedir = './statannotations'
    # _array2pvalue(aFD_array, order, pltsavedir, savefig=True)
    # ###########################################################################################


    # ##################################### 显示ROC曲线-以方法为曲线数据 #####################################
    # datatag_logits = ['Label', 'All-w-Balance-pred', 'All-w-Balance',
    #                            'All-wo-Balance-pred', 'All-wo-Balance']
    # all_methods = ['All-w-Balance', 'All-wo-Balance', ]
    # recordfile = './logits_lists-pos.csv'
    # datainfos, datatag = read_from_excel(recordfile=recordfile,tagline_idx=0, datatag_dis=1)
    #
    # all_method_datas = dict()
    # for method in all_methods:
    #     labels, probs = label_and_prob_convert(
    #         datainfos, n_classes=2, label_idx=0, prob_idx=datatag_logits.index(method))
    #     all_method_datas[method] = dict()
    #     all_method_datas[method]['labels'] = labels
    #     all_method_datas[method]['probs'] = probs
    # get_roc_method(all_method_datas, method='method', n_classes=2, task='test')
    # ######################################################################################################
