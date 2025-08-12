import os
import sys
import copy
import torch
import random
from tqdm import tqdm
import numpy as np
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModel, AutoConfig
from transformers import get_linear_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)
# 设置日志记录
logging.basicConfig(filename='training_log.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))
from base.recordopts import read_from_excel, write_to_excel



# 全局变量
config = {
    'bert_path': '../roberta-pretrained',
    'dataset_path': '../../files',
    'saved_model': './saved_models/mymodel.pth',  # 权重文件保存路径
    'pretrained': './saved_models/stage1-mymodel_epoch19.pth',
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



###############################################################################
# 数据
###############################################################################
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
            if label not in self.labeldict.keys():
                continue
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
    samples_by_class = dict()
    for datainfo in datainfos:
        text_str = datainfo[text_idx]
        label_str = datainfo[label_idx]
        if (text_str in [None, 'null', 'nan', '',]) or (label_str in [None, 'null', 'nan', '',]):
            continue

        if not isinstance(text_str, str):
            continue

        sample = [text_str, label_str]
        if label_str not in samples_by_class.keys():
            samples_by_class[label_str] = []
        samples_by_class[label_str].append(sample)

    # 按类别随机采样后，拼接并打乱
    random.seed(seed)
    train_allclass, val_allclass, test_allclass = [],[],[]
    for class_i, class_samples in samples_by_class.items():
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

###############################################################################
# 网络结构
###############################################################################
class MambaLayer(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        """
        一个简化版的 MambaLayer，模拟选择性状态空间更新：
          - 对输入进行 1x1 线性变换
          - 利用门控机制和两个可学习参数 A、B 以 tanh 激活更新状态
        """
        super(MambaLayer, self).__init__()
        self.d_model = d_model  # 特征维度设置为 32
        self.linear_in = nn.Conv1d(d_model, d_model, kernel_size=1)  # 1x1卷积
        self.gate = nn.Conv1d(d_model, d_model, kernel_size=1)  # 1x1卷积
        self.register_parameter("A", nn.Parameter(torch.randn(d_model)))  # A 的维度应该是 d_model
        self.register_parameter("B", nn.Parameter(torch.randn(d_model)))  # B 的维度应该是 d_model
        self.linear_out = nn.Conv1d(d_model, d_model, kernel_size=1)  # 1x1卷积
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (batch, d_model, T)
        """
        u = self.linear_in(x)  # (batch, d_model, T)
        g = torch.sigmoid(self.gate(x))  # (batch, d_model, T)

        b, d, T = u.shape  # b: batch size, d: d_model, T: sequence length (512)

        # 扩展 A 和 B 的维度以适应批量数据
        A_expanded = self.A.unsqueeze(0).unsqueeze(-1).expand(b, d, T)  # (batch, d_model, T)
        B_expanded = self.B.unsqueeze(0).unsqueeze(-1).expand(b, d, T)  # (batch, d_model, T)

        # 将 u_t 的维度调整为 (batch, d_model, T)
        u_t = u.view(b, d, T)  # 确保 u_t 的形状是 (batch, d_model, T)

        # 初始化状态 h
        h = torch.zeros(b, d, T, device=u.device)  # (batch, d_model, T)

        # 逐步更新时间步（并行化计算）
        for t in range(T):
            u_t_t = u_t[:, :, t].unsqueeze(-1)  # (batch, d_model) -> 选取当前时间步的 u_t，扩展为 (batch, d_model, 1)
            h = torch.tanh(A_expanded * h + B_expanded * u_t_t)  # (batch, d_model, T)

        h_t = h * g  # (batch, d_model, T)

        # 合并时间步
        out = self.linear_out(h_t)

        out = self.dropout(out)
        return out


def z_score_normalize(tensor):
    mean = tensor.mean(dim=0, keepdim=True)
    std = tensor.std(dim=0, keepdim=True)
    return (tensor - mean) / (std + 1e-6)


class ft_model(nn.Module):
    def __init__(self, num_layers=2):
        super(ft_model, self).__init__()
        # 上游的 BERT 模型
        self.context_model = AutoModel.from_pretrained(config['bert_path'])
        # 保证 emb_dim == d_model
        # 构造 N 层 MambaLayer
        d_model = int(config['emb_dim']),
        if not isinstance(d_model, int):
            d_model = d_model[0]
        self.layers = nn.ModuleList([MambaLayer(d_model) for _ in range(num_layers)])
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model*4, 256),
            nn.ReLU(),
            nn.Linear(256, config['n_class'])
        )

    def forward(self, batch_input_tokens):
        # 获取 RoBERTa 的输出
        outputs = self.context_model(batch_input_tokens)
        seq_out = outputs.last_hidden_state

        output_pooling = outputs.pooler_output

        # 对所有 token 的表示进行平均池化
        attention_mask = batch_input_tokens.ne(0).float()
        sum_embeddings = torch.sum(seq_out * attention_mask.unsqueeze(-1), dim=1)
        sum_mask = torch.sum(attention_mask, dim=1).unsqueeze(-1)
        mean_pooling = sum_embeddings / sum_mask

        # 转置成 [B, E, T] 给 MambaLayer
        x = seq_out.permute(0, 2, 1)

        # 逐层 MambaLayer 处理
        for layer in self.layers:
            x = layer(x)

        # 转回 [B, T, E]
        x = x.permute(0, 2, 1)

        # 取第一个 token（CLS）向量做分类
        cls_vec = x[:, 0, :]

        # 融合特征
        combined_features = torch.cat([
            cls_vec, output_pooling, mean_pooling, seq_out[:, 0, :]], dim=-1)

        # 标准化融合特征
        normalized_features = z_score_normalize(combined_features)

        # 分类
        logits = self.classifier(normalized_features)
        return logits




###############################################################################
# 损失函数
###############################################################################
# def CELoss(pred_outs, labels):
#     """
#         pred_outs: [batch, clsNum]
#         labels: [batch]
#     """
#     loss = nn.CrossEntropyLoss()
#     loss_val = loss(pred_outs, labels)
#     return loss_val

class CELoss(nn.Module):
    def __init__(self, ):
        super(CELoss, self).__init__()

    def forward(self, pred_outs, labels):
        loss = nn.CrossEntropyLoss()
        loss_val = loss(pred_outs, labels)
        return loss_val


class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, weight=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 确保预测为概率分布
        log_pt = nn.functional.log_softmax(inputs, dim=-1)
        pt = torch.exp(log_pt)
        # 计算损失
        loss = -self.alpha * (1 - pt) ** self.gamma * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


###############################################################################
# 训练与验证
###############################################################################
def train_worker(model, train_dataloader, test_dataloader, loss_func, optimizer, scheduler, config):
    best_dev_fscore, best_test_fscore = 0, 0
    best_dev_fscore_macro, best_dev_fscore_micro, \
        best_test_fscore_macro, best_test_fscore_micro = 0, 0, 0, 0
    best_epoch = 0
    # 设定梯度累积的次数，假设每4个batch累积一次梯度
    accumulation_steps = max(1, round(32 / config['batch_train']))  # 每隔 4 个 batch 更新一次梯度

    for epoch in range(config['epoch']):
        model.train()
        # # 在前1/5冻结context_model层
        # if epoch < config['epoch'] // 5:
        #     for param in model.context_model.parameters():
        #         param.requires_grad = False
        # else:
        #     # 后程逐步解冻
        #     unfreeze_layers(model)

        for i_batch, data in tqdm(enumerate(train_dataloader), desc='training is on ...', dynamic_ncols=True):
            if i_batch > train_sample_num:
                print(i_batch, train_sample_num)
                break

            """Prediction"""
            batch_input_tokens, batch_labels = data
            batch_input_tokens, batch_labels = batch_input_tokens.cuda(), batch_labels.cuda()

            # 模型预测
            pred_logits = model(batch_input_tokens)

            # 计算损失
            loss_val = loss_func(pred_logits, batch_labels)

            # 反向传播并累积梯度
            loss_val.backward()

            # 每隔 accumulation_steps 个 batch 更新一次梯度
            if (i_batch + 1) % accumulation_steps == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])

                # 更新模型参数
                optimizer.step()

                # 更新学习率调度器
                scheduler.step()

                # 清空梯度，准备下一次梯度累积
                optimizer.zero_grad()

            # 如果每次都更新，可以不需要在每个batch上调用zero_grad
            # 如果是每个批次处理，您可以在此处调用优化器的 zero_grad 方法
            # optimizer.zero_grad()

        model.eval()

        test_acc, test_pred_list, test_label_list = _CalACC(model, test_dataloader)
        test_pre, test_rec, test_fbeta, _ = precision_recall_fscore_support(test_label_list, test_pred_list,
                                                                            average='weighted')

        torch.save({'model_state_dict': model.state_dict(), },
                   '{}_epoch{}.pth'.format(config['saved_model'].rsplit('.pth', 1)[0], epoch))

        test_res = {'acc':test_acc, 'pre':test_pre, 'rec':test_rec, 'fscore':test_fbeta, }
        log_to_tensorboard(writer, epoch, test_res)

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
# 载入模型权重
def load_model_weights(model, model_path):
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model weights from {model_path}")
    return model


# 定义用于记录日志的函数
def log_to_tensorboard(writer, epoch, test_res, prefix="train"):
    test_acc, test_pre, test_rec, test_fscore = test_res['acc'], test_res['pre'], test_res['rec'], test_res['fscore'],
    writer.add_scalar(f'{prefix}/accuracy', test_acc, epoch)
    writer.add_scalar(f'{prefix}/precision', test_pre, epoch)
    writer.add_scalar(f'{prefix}/recall', test_rec, epoch)
    writer.add_scalar(f'{prefix}/fscore', test_fscore, epoch)


# 逐步解冻的函数
def unfreeze_layers(model):
    for param in model.context_model.parameters():
        param.requires_grad = True


# 定义一个LambdaLR调度器, 用来调整学习率
def lr_lambda(epoch, total_epochs):
    if epoch <= total_epochs // 5:
        return (epoch + 1) / (total_epochs // 5)  # 前1/5：线性增加
    else:
        return (total_epochs - epoch) / (total_epochs*4 // 5)  # 后4/5：线性减小





if __name__ == '__main__':
    torch.cuda.empty_cache()
    make_batch = make_batch_roberta

    recordfile_trainval = config['dataset_path'] + '/original_data_eRisk2018-len512.csv'  # 177176行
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

    model = ft_model(num_layers=1)

    # 加载已训练的权重
    if len(str(config['pretrained'])) > len('.pth'):
        model = load_model_weights(model, config['pretrained']).cuda()
    else:
        model = model.cuda()

    # training process
    model.train()
    writer = SummaryWriter()  # 用于TensorBoard记录
    num_warmup_steps = len(train_dataset)
    num_training_steps = len(train_dataset) * config['epoch']
    train_sample_num = int(len(train_dataloader))
    # loss_func = FocalLoss(alpha=0.25, gamma=2)
    loss_func = CELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps,
                                                num_training_steps=num_training_steps)
    # # 设定优化器
    # optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    # # 使用LambdaLR在optimizer上进行调度
    # scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: lr_lambda(epoch, config['epoch']))

    train_worker(model, train_dataloader, test_dataloader, loss_func, optimizer, scheduler, config)
