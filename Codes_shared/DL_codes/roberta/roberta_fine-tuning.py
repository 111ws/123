import os
import sys
import copy
import torch
import random
from tqdm import tqdm
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModel, AutoConfig
from transformers import get_linear_schedule_with_warmup
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))
from base.recordopts import read_from_excel, write_to_excel



# 全局变量
config = {
    'bert_path': '../roberta-pretrained',
    'dataset_path': '../../files',
    'saved_model': './saved_models/mymodel.pth',  # 权重文件保存路径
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
            context, label = sample_label[0], sample_label[-1]
            # 截取过长的文本(xlm-roberta-base预训练模型默认的emb_dim为768)
            if len(context)>self.context_maxlen:
                context = context[:self.context_maxlen]
            self.dialogs.append([context, self.labeldict[label]])
            self.labelSet.add(self.labeldict[label])

        self.labelList = sorted(self.labelSet)

    def __len__(self):
        return len(self.dialogs)

    def __getitem__(self, idx):
        return self.dialogs[idx], self.labelList, self.labeldict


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
    batch_input, batch_labels = [], []
    for session in sessions:
        data = session[0]
        label_list = session[1]
        context, label = data[0], data[1]

        concat_string = context.strip()
        batch_input.append(encode_right_truncated(concat_string, roberta_tokenizer))

        if len(label_list) > 3:
            label_ind = label_list.index(label)
        else:
            label_ind = label_list.index(label)
        batch_labels.append(label_ind)

    batch_input_tokens = padding(batch_input, roberta_tokenizer)
    batch_labels = torch.tensor(batch_labels)

    return batch_input_tokens, batch_labels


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
    correct = 0
    label_list = []
    pred_list = []

    # label arragne
    with torch.no_grad():
        for i_batch, data in tqdm(enumerate(dataloader), desc='testing is on...', dynamic_ncols=True):
            # Prediction
            batch_input_tokens, batch_labels = data
            batch_input_tokens, batch_labels = batch_input_tokens.cuda(), batch_labels.cuda()

            pred_logits = model(batch_input_tokens)  # (Batch, clsNum)

            # Calculation
            pred_label = pred_logits.argmax(1).cpu().numpy()
            true_label = batch_labels.cpu().numpy()

            pred_list += pred_label.tolist()
            label_list += true_label.tolist()
            correct += np.sum(pred_label==true_label)
        acc = correct / len(label_list)
    return acc, pred_list, label_list


###############################################################################
# Helper Functions
###############################################################################
'''根据设定参数划分数据集(train,val,test)'''
def split_dataset(recordfile, datatag_text='Processed_Text', datatag_label='Label',
                  sample_percent=1.0, trainval_percent=0.8, train_percent=0.8, seed=0):
    """
    :param recordfile: 数据集csv文档路径
    :return: train,val,test文件列表
    """
    datainfos, datatags = read_from_excel(recordfile, tagline_idx=0, datatag_dis=1)
    text_idx = datatags.index(datatag_text)
    label_idx = datatags.index(datatag_label)

    # 按类别整合样本
    samples_allclass = dict()
    for datainfo in datainfos:
        text_str = datainfo[text_idx]
        label_str = datainfo[label_idx]
        if (text_str in [None, 'null', 'nan', '',]) or (label_str in [None, 'null', 'nan', '',]):
            continue

        if not isinstance(text_str, str):
            continue

        sample = [text_str, label_str]
        if label_str not in samples_allclass.keys():
            samples_allclass[label_str] = []
        samples_allclass[label_str].append(sample)

    # 按类别随机采样后，拼接并打乱
    random.seed(seed)
    train_allclass, val_allclass, test_allclass = [],[],[]
    for class_i, class_samples in samples_allclass.items():
        list_index = list(range(len(class_samples)))
        random.shuffle(list_index)
        total_num = round(len(class_samples)*sample_percent)
        len_train = int(total_num * trainval_percent * train_percent)
        len_val = int(total_num * trainval_percent) - len_train
        len_test = total_num - int(total_num * trainval_percent)
        train_idx = list_index[:len_train]
        val_idx = list_index[len_train:len_train+len_val]
        test_idx = list_index[len_train+len_val:total_num]

        train = [class_samples[i] for i in train_idx]
        val = [class_samples[i] for i in val_idx]
        test = [class_samples[i] for i in test_idx]

        train_allclass = train_allclass + train
        val_allclass = val_allclass + val
        test_allclass = test_allclass + test

    random.shuffle(train_allclass)
    random.shuffle(val_allclass)
    random.shuffle(test_allclass)

    return {'train': train_allclass, 'val': val_allclass, 'test': test_allclass}



if __name__ == '__main__':
    # 在文件开头添加设备配置
    import torch
    
    # Mac环境设备配置
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    make_batch = make_batch_roberta

    recordfile_trainval = config['dataset_path'] + '/original_data_eRisk2018-len512.csv'  #
    recordfile_test = config['dataset_path'] + '/original_data_eRisk2019-len512.csv'
    # 原始数据集比例为：320/(320+152)=0.678
    datasets_trainval = split_dataset(recordfile_trainval, datatag_text='Processed_Text',
                             datatag_label='Label',
                             sample_percent=1.0, trainval_percent=1.0, train_percent=320/(320+152), seed=0)
    dataset_test = split_dataset(recordfile_test, datatag_text='Processed_Text',
                             datatag_label='Label',
                             sample_percent=1.0, trainval_percent=0.0, train_percent=0.0, seed=0)

    samples_train = copy.deepcopy(datasets_trainval['train'])
    samples_val = copy.deepcopy(datasets_trainval['val'])
    samples_test = copy.deepcopy(dataset_test['test'])
    samples_test_len = len(samples_test)
    samples_train_len = len(samples_train)

    train_dataset = eRisk_loader(samples_train)
    train_dataloader = DataLoader(train_dataset, batch_size=config['batch_train'], shuffle=True,
                                  num_workers=config['num_workers'], collate_fn=make_batch)
    dev_dataset = eRisk_loader(samples_val)
    dev_dataloader = DataLoader(dev_dataset, batch_size=config['batch_test'], shuffle=False,
                                num_workers=config['num_workers'], collate_fn=make_batch)

    test_dataset = eRisk_loader(samples_test)
    test_dataloader = DataLoader(test_dataset, batch_size=config['batch_test'], shuffle=False,
                                 num_workers=config['num_workers'], collate_fn=make_batch)

    # 将第266行的 .cuda() 改为 .to(device)
    model = ft_model().to(device)
    
    # 将第160行和第290行的 .cuda() 改为 .to(device)
    batch_input_tokens, batch_labels = batch_input_tokens.to(device), batch_labels.to(device)
    
    # 注释掉第236行的CUDA缓存清理
    # torch.cuda.empty_cache()
    model.train()

    # training process
    num_warmup_steps = len(train_dataset)
    num_training_steps = len(train_dataset) * config['epoch']
    train_sample_num = int(len(train_dataloader))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps,
                                                num_training_steps=num_training_steps)

    best_dev_fscore, best_test_fscore = 0, 0
    best_dev_fscore_macro, best_dev_fscore_micro, \
        best_test_fscore_macro, best_test_fscore_micro = 0, 0, 0, 0
    best_epoch = 0
    for epoch in range(config['epoch']):
        model.train()
        for i_batch, data in tqdm(enumerate(train_dataloader), desc='training is on ...', dynamic_ncols=True):
            if i_batch > train_sample_num:
                print(i_batch, train_sample_num)
                break

            """Prediction"""
            batch_input_tokens, batch_labels = data
            batch_input_tokens, batch_labels = batch_input_tokens.cuda(), batch_labels.cuda()

            pred_logits = model(batch_input_tokens)

            """Loss calculation & training"""
            loss_val = CELoss(pred_logits, batch_labels)

            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           config[
                                               'max_grad_norm'])  # Gradient clipping is not in AdamW anymore (so you can use amp without issue)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        model.eval()

        test_acc, test_pred_list, test_label_list = _CalACC(model, test_dataloader)
        test_pre, test_rec, test_fbeta, _ = precision_recall_fscore_support(test_label_list, test_pred_list,
                                                                            average='weighted')

        torch.save({'model_state_dict': model.state_dict(), },
                   '{}_epoch{}.pth'.format(config['saved_model'].rsplit('.pth', 1)[0], epoch))

        """Best Score & Model Save"""
        if test_fbeta > best_test_fscore:
            best_test_fscore = test_fbeta
            best_epoch = epoch
            torch.save({
                'model_state_dict': model.state_dict(),
            }, config['saved_model'])
        print('epoch: {}, accuracy: {:.6f}, precision: {:.6f}, recall: {:.6f}, fscore: {:.6f}'.
              format(epoch + 1, test_acc, test_pre, test_rec, test_fbeta))
    print('Final Fscore ## test-fscore: {}, test_epoch: {}'.format(best_test_fscore, best_epoch))
    print('----------------------------------------------------------------\n\n')
