import os
import sys
import copy
import torch
import random
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModel, AutoConfig
from transformers import get_linear_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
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
    'saved_model': './saved_models/mymodel_epoch38.pth',  # 权重文件保存路径
    'pretrained': '',
    'emb_dim': 768,                               # roberta-base预训练模型默认的emb_dim为768
    'feat_dim': 1024,                             # Qwen3-Embedding-0.6B Embedding Dimension =1024
    'n_class': 2,
    'batch_train': 8,
    'batch_test': 8,
    'num_workers': 2,
    'epoch': 40,
    'lr': 1e-5,
    'max_grad_norm': 10
}

roberta_tokenizer = AutoTokenizer.from_pretrained(config['bert_path'])



###############################################################################
# 数据
###############################################################################
'''数据生成器'''
class eRisk_loader(Dataset):
    def __init__(self, samples, csv_file=None):
        self.dialogs = []
        self.labelSet = set()
        self.labeldict = {0: 0, '0': 0, 1: 1, '1': 1}
        self.context_maxlen = 512
        self.csv_file = csv_file
        self.csv_data = pd.read_csv(csv_file) if csv_file else None

        # 避免深拷贝，直接操作原始数据
        for sample_label in samples:
            idx, context, feats, label = sample_label[0], sample_label[1], sample_label[2], sample_label[-1]
            if label not in self.labeldict:
                continue
            if isinstance(feats, str):
                feats_array = list(map(float, feats.split(',')))
            else:
                feats_array = feats
            context = context[:self.context_maxlen]
            self.dialogs.append([int(idx), context, feats_array, self.labeldict[label]])
            self.labelSet.add(self.labeldict[label])

        self.labelList = sorted(self.labelSet)

    def __len__(self):
        return len(self.dialogs)

    def __getitem__(self, idx):
        data = self.dialogs[idx]
        return int(data[0]), data[1], np.array(data[2], dtype=np.float32), data[3]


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
    batch_idx, batch_input, batch_feats, batch_labels = [], [], [], []
    for session in sessions:
        idx, context, feats, label = session[0], session[1], session[2], session[3]

        concat_string = context.strip()
        batch_input.append(encode_right_truncated(concat_string, roberta_tokenizer))

        batch_labels.append(label)
        batch_feats.append(feats)
        batch_idx.append(idx)

    # Padding the inputs
    batch_input_tokens = padding(batch_input, roberta_tokenizer)

    # Convert batch_feats from list of numpy arrays to a single numpy array for better performance
    batch_feats = np.array(batch_feats)  # Ensure this is a numpy array first
    batch_feats = torch.tensor(batch_feats, dtype=torch.float32)  # Create tensor from numpy array

    batch_labels = torch.tensor(batch_labels, dtype=torch.long)
    batch_idxs = copy.deepcopy(batch_idx)

    return batch_idxs, batch_input_tokens, batch_feats, batch_labels


'''根据设定参数划分数据集(train,val,test)'''
def split_dataset(recordfile,
                  datatag_idx='__idx',
                  datatag_text='Processed_Text',
                  datatag_label='Label',
                  datatag_feats='Qwen3_Feats',
                  sample_percent=1.0,
                  trainval_percent=0.8,
                  train_percent=0.8,
                  seed=0):
    """
    从 Excel 中读取文本、标签和外部特征（字符串逗号分隔），返回分好 train/val/test 的样本列表，
    样本格式为 [text (str), feats_list (list of float), label (原始)]
    """
    datainfos, datatags = read_from_excel(recordfile, tagline_idx=0, datatag_dis=1)
    id_idx = datatags.index(datatag_idx)
    text_idx  = datatags.index(datatag_text)
    label_idx = datatags.index(datatag_label)
    feats_idx = datatags.index(datatag_feats)

    samples_by_class = {}
    for info in datainfos:
        id        = int(info[id_idx])
        text      = info[text_idx]
        feats_str = info[feats_idx]
        label     = int(info[label_idx])
        # 跳过空值或不合法
        if not isinstance(text, str) or text.strip()=='' or feats_str is None or str(feats_str).strip()=='':
            continue
        # 解析空格分隔的浮点数字符串为列表
        try:
            feats_list = [float(x) for x in str(feats_str).split(',')]
        except Exception:
            continue
        # 分类汇总
        samples_by_class.setdefault(label, []).append([id, text, feats_list, label])

    # 按类别随机采样后，拼接并打乱
    random.seed(seed)
    train_allclass, val_allclass, test_allclass = [], [], []
    for class_i, class_samples in samples_by_class.items():
        list_index = list(range(len(class_samples)))
        random.shuffle(list_index)
        total_num = round(len(class_samples) * sample_percent)
        len_train = int(total_num * trainval_percent * train_percent)
        len_val = int(total_num * trainval_percent) - len_train
        len_test = total_num - int(total_num * trainval_percent)
        train_idx = list_index[:len_train]
        val_idx = list_index[len_train:len_train + len_val]
        test_idx = list_index[len_train + len_val:total_num]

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
            nn.Linear(d_model*4+config['feat_dim'], 256),
            nn.ReLU(),
            nn.Linear(256, config['n_class'])
        )

    def forward(self, batch_input_tokens, batch_feats):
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
            cls_vec, output_pooling, mean_pooling, seq_out[:, 0, :], batch_feats], dim=-1)

        # 标准化融合特征
        normalized_features = z_score_normalize(combined_features)

        # 分类
        logits = self.classifier(normalized_features)
        return logits


###############################################################################
# 验证
###############################################################################
def _CalACC(model, dataloader, csv_out):
    model.eval()
    label_list = []
    pred_list = []

    # label arrange
    with torch.no_grad():
        for i_batch, data in tqdm(enumerate(dataloader), desc='testing is on...', dynamic_ncols=True):
            # Prediction
            batch_ids, batch_input_tokens, batch_feats, batch_labels = data
            # 在文件开头添加设备配置
            import torch
            
            # Mac环境设备配置
            if torch.backends.mps.is_available():
                device = torch.device('mps')
                print("使用Apple Silicon GPU (MPS)")
            else:
                device = torch.device('cpu')
                print("使用CPU")
            
            # 修改第334行
            # 原代码：batch_input_tokens, batch_feats, batch_labels = batch_input_tokens.cuda(), batch_feats.cuda(), batch_labels.cuda()
            batch_input_tokens, batch_feats, batch_labels = batch_input_tokens.to(device), batch_feats.to(device), batch_labels.to(device)

            pred_logits = model(batch_input_tokens, batch_feats)  # (Batch, clsNum)

            # Calculation
            pred_label = pred_logits.argmax(1).cpu().numpy()  # Move to CPU
            true_label = batch_labels.cpu().numpy()  # Move to CPU
            logits = F.softmax(pred_logits, dim=1).cpu().numpy()  # Move to CPU

            # Prepare data for CSV output
            datainfos = list(zip(batch_ids, true_label, pred_label, logits.tolist()))
            write_to_csv(datainfos, csv_out)

            label_list.extend(true_label.tolist())
            pred_list.extend(pred_label.tolist())

            # Free up memory
            del batch_input_tokens, batch_feats, batch_labels, pred_logits
            # 注释掉第352行和第403行的CUDA缓存清理
            # torch.cuda.empty_cache()  # Clear cache to prevent memory buildup
            # torch.cuda.empty_cache()

    return label_list, pred_list


def write_to_csv(datainfos, csv_out):
    df = pd.DataFrame(datainfos, columns=['idx', 'label', 'pred', 'logits'])

    # Write to CSV with header only if the file is empty
    if not os.path.exists(csv_out) or os.path.getsize(csv_out) == 0:
        df.to_csv(csv_out, mode='w', header=True, index=False, encoding='utf-8')
    else:
        df.to_csv(csv_out, mode='a', header=False, index=False, encoding='utf-8')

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
    ######################################## 利用模型进行预测 ########################################
    torch.cuda.empty_cache()
    make_batch = make_batch_roberta

    recordfile_test = config['dataset_path'] + '/original_data_eRisk2019-len512_w_qwenfeats.csv'
    dataset_test = split_dataset(recordfile_test, datatag_text='Processed_Text',
                                 datatag_label='Label', sample_percent=1.0,
                                 trainval_percent=0.0, train_percent=0.0, seed=0)

    # 先text+emo+sentiment，后俩text+emo与text+sentiment
    samples_test = copy.deepcopy(dataset_test['test'])
    samples_test_len = len(samples_test)

    test_dataset = eRisk_loader(samples_test)
    test_dataloader = DataLoader(test_dataset, batch_size=config['batch_test'], shuffle=False,
                                 num_workers=config['num_workers'], collate_fn=make_batch)

    model = ft_model(num_layers=1)
    state_dict = torch.load(config['saved_model'])
    model.load_state_dict(state_dict['model_state_dict'])
    model = model.cuda()
    model.eval()

    recordfile = './logits_lists.csv'
    test_label_list, test_pred_list = _CalACC(model, test_dataloader, recordfile)

    test_pre, test_rec, test_fbeta, _ = precision_recall_fscore_support(test_label_list, test_pred_list,
                                                                        average='weighted')
    correct = np.sum(np.array(test_pred_list) == np.array(test_label_list))
    test_acc = correct / len(test_label_list)
    print('accuracy: {:.6f}, precision: {:.6f}, recall: {:.6f}, fscore: {:.6f}'.
          format(test_acc, test_pre, test_rec, test_fbeta))

    # datainfos = list(map(list, zip(test_id_list, test_label_list, test_pred_list, test_logits_list)))
    # datatag_logits = ['idx', 'label', 'pred', 'logits']
    # recordfile = './logits_lists.csv'
    # write_to_excel(datainfos=datainfos,
    #                datatag=datatag_logits,
    #                recordfile=recordfile,
    #                tagline_idx=0,
    #                datatag_dis=1)
    ######################################################################################################
