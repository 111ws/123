import os
import re
import sys
import time
import torch
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from torch import Tensor
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))

# —————————— 配置区 ——————————
QWEN_MODEL  = "./Qwen3-Reranker-0.6B"
GPUS        = [0]
REQUEST_DELAY = 0.1
BATCH_SIZE    = 1
FILE_PAIRS = [
    {"in":  "../../files/original_data_eRisk2018-len512.csv",
     "out": "../../files/original_data_eRisk2018-len512_w_qwenfeats.csv"},
    {"in":  "../../files/original_data_eRisk2019-len512.csv",
     "out": "../../files/original_data_eRisk2019-len512_w_qwenfeats.csv"},
]


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """
    获取每个输入的最后一个有效token对应的特征表示。
    """
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def format_instruction(instruction, query, doc):
    """
    This function formats the instruction, query, and document into a unified string.
    :param instruction: A string that describes the task to be performed (e.g., sentiment classification).
    :param query: The question or task related to the document (e.g., "Classify the sentiment").
    :param doc: The document to be processed.
    :return: A formatted string combining all the components.
    """
    if instruction is None:
        instruction = 'Classify the sentiment of the following document into three categories: 0 for positive, 1 for neutral, and 2 for negative sentiment.'
    output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction, query=query, doc=doc)
    return output


def process_inputs(pairs, tokenizer, device):
    """
    Process input text by encoding and padding.
    :param pairs: A list of instruction-query-document pairs.
    :return: Tokenized and padded inputs.
    """
    max_length = 512  # 最大文本长度

    # 设置任务的前缀和后缀
    prefix = "
