# !pip install nltk
# !pip install tqdm
# !pip install beautifulsoup4
# !pip install lxml

import os
import re
import sys
import csv
import copy
import nltk
import Levenshtein
import pandas as pd
from lxml import etree
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from bs4 import BeautifulSoup
from nltk.stem import WordNetLemmatizer
from tqdm import tqdm
from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))
from base.fileopts import get_filedirdict,split_filepath
from base.recordopts import read_from_excel, write_to_excel

# 下载必要的NLTK资源
# nltk.download('wordnet')
# nltk.download('punkt')
# nltk.download('stopwords')



# 处理单个XML文件的函数，尝试多种编码方式
def process_files(file_paths, stop_words, lemmatizer, data_label, passage_maxlen=1024):
    processed_data = []
    encodings = ['utf-8', 'iso-8859-1', 'latin1', 'cp1252']  # 尝试的编码列表

    for file_path in file_paths:
        chunk_data = []
        for encoding in encodings:
            try:
                # # 打印文件大小和前几行内容以检查文件是否正确读取
                # print(f"Processing file: {file_path}, Size: {os.path.getsize(file_path)} bytes")
                # with open(file_path, 'r', encoding='utf-8') as file:
                #     content = file.read()
                #     print(f"File content preview: {content[:50]}")  # 打印前500个字符以检查内容

                # 解析 XML 文件
                parser = etree.XMLParser(recover=True)
                tree = etree.parse(file_path, parser)
                root = tree.getroot()

                id_tag = root.find('ID')
                if id_tag is None:
                    print(f"Warning: 'ID' tag not found in file: {file_path}")
                    return processed_data  # 跳过这个文件

                user_id = id_tag.text.strip()  # 提取用户ID
                label = data_label             # 获取用户标签
                chunk = int(split_filepath(file_path,2,2).split('chunk')[-1])

                writings = root.findall('WRITING')

                for writing in writings:
                    title = writing.findtext('TITLE', '').strip()
                    date = writing.findtext('DATE', '').strip()
                    text = writing.findtext('TEXT', '').strip()

                    processed_text = process_text(text, stop_words, lemmatizer)
                    processed_title = process_text(title, stop_words, lemmatizer)

                    # 将所有提取到的数据存储到一个字典中
                    # eRisk数据集的各单个XML文件，各条信息按时间顺序逆序排列，即越靠前的信息越新！
                    chunk_data.insert(0,
                    {
                        'User_ID': user_id,
                        'Title': processed_title,
                        'Date': date,
                        'Processed_Text': processed_text,
                        'Chunk': chunk,
                        'Label': label,
                    })
                # 成功读取后跳出编码尝试
                break

            except Exception as e:
                print(f"Error processing file {file_path} with encoding {encoding}: {e}")

        # 同一患者chunk1~chunk10的数据，chunk越大的信息越新！
        processed_data.extend(chunk_data)

    # 以段落形式，对多段对话进行整合
    processed_passage = sentence_to_passage(processed_data, passage_maxlen=passage_maxlen)

    return processed_passage


# 以段落形式，对多段对话进行整合
def sentence_to_passage(processed_data, passage_maxlen=1024):
    sentences = copy.deepcopy(processed_data)

    passages_dict = dict()
    for sentence in sentences:
        title = sentence['Title']
        text = sentence['Processed_Text']
        chunk = sentence['Chunk']
        user_id = sentence['User_ID']
        date = sentence['Date']
        label = sentence['Label']

        title_len = len(title)
        text_len = len(text)

        if title_len<1 and text_len<1:
            continue

        if user_id not in passages_dict.keys():
            passages_dict[user_id] = dict()

        if chunk not in passages_dict[user_id].keys():
            passages_dict[user_id][chunk] = []

        real_texts = []
        if title_len<1 and text_len>=1:
            real_texts = [text]
        elif title_len>=1 and text_len<1:
            real_texts = [title]
        elif title_len>=1 and text_len>=1:
            real_texts = [title, text]

        # 仅当新纪录与上一条记录相似度不够高时，新增记录
        for real_text in real_texts:
            new_record = {
                'User_ID': user_id,
                'Title': '',
                'Date': date,
                'Processed_Text': real_text,
                'Chunk': chunk,
                'Label': label,
            }
            if len(passages_dict[user_id][chunk]) > 0:
                last_text = passages_dict[user_id][chunk][-1]['Processed_Text']
                sim_ratio = Levenshtein.ratio(real_text, last_text)
                sim_distance = Levenshtein.distance(real_text, last_text)
                if sim_ratio < 0.85 and sim_distance > 2:
                    passages_dict[user_id][chunk].append(new_record)
            else:
                passages_dict[user_id][chunk].append(new_record)

    passages = []
    for user, chunk_messages in passages_dict.items():
        for chunk, messages in chunk_messages.items():
            new_record = {
                'User_ID': user,
                'Title': '',
                'Date': messages[0]['Date'],
                'Processed_Text': [],
                'Label': messages[0]['Label'],
            }

            for message in messages:
                sentence = message['Processed_Text']
                passage_new_list = copy.deepcopy(new_record['Processed_Text'])
                passage_new_list.append(sentence)
                passage_new_str = '. '.join(passage_new_list)
                if len(passage_new_str) > passage_maxlen:
                    if len(passage_new_list)>1:
                        passages.append(new_record)
                        new_record = {
                            'User_ID': user,
                            'Title': '',
                            'Date': message['Date'],
                            'Processed_Text': [],
                            'Label': message['Label'],
                        }
                new_record['Processed_Text'].append(sentence)
            passages.append(new_record)

    passages_str = []
    for passage in passages:
        passage_str = copy.deepcopy(passage['Processed_Text'])
        passage['Processed_Text'] = '. '.join(passage_str)
        passages_str.append(passage)

    return passages_str



##################################################################################
def init(xml_files_dict, truth_file_path):
    # 查找并读取 test_subject96_1 的 XML 文件
    subject_id = "test_subject96"
    subject_file = None

    xml_files = copy.deepcopy(xml_files_dict)
    for chunk, files in xml_files.items():
        for file in files:
            file_path = os.path.join(chunk,file)
            try:
                # 使用 lxml 解析 XML 文件
                parser = etree.XMLParser(recover=True)
                tree = etree.parse(file_path, parser)
                root = tree.getroot()

                # 检查是否为 subject1028 的文件
                id_tag = root.find('ID')
                if id_tag is not None and id_tag.text == subject_id:
                    subject_file = file_path
                    break
            except Exception as e:
                print(f"Error processing file {file_path}: {e}")

    if subject_file:
        print(f"找到文件: {subject_file}")

        try:
            # 读取并解析文件
            parser = etree.XMLParser(recover=True)
            tree = etree.parse(subject_file, parser)
            root = tree.getroot()

            # 打印文件的前500字符
            with open(subject_file, 'r', encoding='utf-8') as file:
                content = file.read()
                print("文件内容前500字符：")
                # print(content[:500])

            # 查找 WRITING 标签，检查是否能够成功提取
            writings = root.findall('WRITING')
            print(f"找到 {len(writings)} 个 WRITING 标签")

            # 显示第一个 WRITING 标签的内容作为示例
            if writings:
                print("第一个 WRITING 标签内容：")
                print(etree.tostring(writings[0], pretty_print=True, encoding='unicode'))

        except Exception as e:
            print(f"Error reading file {subject_file}: {e}")
    else:
        print(f"未找到与 {subject_id} 相关的 XML 文件，请检查目录路径或文件内容。")

    # 加载抑郁症标签文件
    labels_dict = {}
    try:
        truth_df = pd.read_csv(truth_file_path, sep="\s+", header=None, names=["User_ID", "Label"])
        labels_dict = dict(zip(truth_df["User_ID"], truth_df["Label"]))
        print("抑郁症标签文件读取成功。")
    except Exception as e:
        print(f"抑郁症标签文件读取失败: {e}")

    # 处理患者各chunk信息
    xmlfiles_data_w_label = dict()
    for chunk, files in xml_files.items():
        for file in files:
            user_id = '_'.join(file.split('_')[:-1])
            if user_id not in labels_dict.keys():
                print('{} not in labels_dict keys'.format(user_id))
                continue

            if user_id not in xmlfiles_data_w_label.keys():
                xmlfiles_data_w_label[user_id] = {'data':[], 'label':-1,}
            xmlfiles_data_w_label[user_id]['label'] = labels_dict[user_id]
            xmlfiles_data_w_label[user_id]['data'].append(os.path.join(chunk,file).replace('\\','/'))

    return xmlfiles_data_w_label


def get_xml_files(data_dir,truth_file_path):
    subject_id = "subject1028"

    # 文件是用空格作为分隔符
    try:
        truth_df = pd.read_csv(truth_file_path, sep="\s+", header=None, names=["User_ID", "Label"])
        print("文件读取成功，显示前几行：")
        print(truth_df.head())  # 显示文件的前几行
    except Exception as e:
        print(f"文件读取失败: {e}")

    # 查找 subject 的前五行数据
    subject_rows = truth_df[truth_df["User_ID"] == subject_id].head(5)

    if not subject_rows.empty:
        print(f"前五行数据 for {subject_id}:")
        print(subject_rows)
    else:
        print(f"No entry found for {subject_id}")

    # 获取所有 XML 文件的路径
    xml_files = [os.path.join(data_dir, filename) for filename in os.listdir(data_dir) if filename.endswith(".xml")]

    return xml_files


# 处理文本的函数：去除URL，参考符号，数字，分词，去除停用词和词形还原
# def process_text(text, stop_words, lemmatizer):
#     text = str(text).lower()  # 转为小写字符串
#     text = re.sub(r"https\S+|www\S+|https\S+", '', text)  # 去除URL
#     words = word_tokenize(text)  # 分词
#     words = [lemmatizer.lemmatize(word) for word in words if word.isalpha() and (word not in stop_words) and (len(word) >= 3)]  # 词形还原并去除停用词和长度小于3的词
#     return ' '.join(words)


def process_text(text, stop_words, lemmatizer=WordNetLemmatizer()):
    text = str(text)  # 转为小写字符串
    text = re.sub(r"https\S+|www\S+|https\S+", '', text)  # 去除URL
    words = word_tokenize(text)  # 分词
    # words = [lemmatizer.lemmatize(word) for word in words if word.isalpha() and (word not in stop_words) and (len(word) >= 1)]  # 词形还原并去除停用词和长度小于3的词
    return ' '.join(words)


# 定义数据清理的函数
def clean_text(text, stop_words=set(stopwords.words('english')),lemmatizer=WordNetLemmatizer()):
    text = str(text).lower()  # 转为小写字符串
    text = re.sub(r"https\S+|www\S+|https\S+", '', text)  # 去除URL
    words = word_tokenize(text)  # 分词
    words = [lemmatizer.lemmatize(word) for word in words if word.isalpha() and len(word) >= 3]  # 词形还原并删除长度小于3的单词
    return ' '.join(words)





if __name__ == '__main__':
    # 设置文件夹路径
    rootdir = '/Users/macbookpro/Downloads/graduations-eRisk-anorexia(2)/Original/eRisk2018/'
    #  2017数据集
    data_dir = rootdir + '2017/'
    truth_file_path = rootdir + '2017/risk_golden_truth.txt'
    # # 2018数据集
    # data_dir = rootdir + '2018/task1-depression/'
    # truth_file_path = rootdir + '2018/task1-depression/risk-golden-truth-test.txt'
    # 初始化停用词和词形还原器
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()


    ######################################### 解析原始数据-2017/2018格式 #########################################
    # 保存处理后的数据
    all_processed_data = []

    # 获取所有XML文件路径
    subdirs = [subdir for subdir in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, subdir))]
    subdirs = ['chunk {}'.format(len(subdirs) - i) for i in range(len(subdirs))]  # 2017数据集
    # subdirs = ['chunk{}'.format(len(subdirs) - i) for i in range(len(subdirs))]  # 2018数据集
    xml_files = [get_filedirdict(os.path.join(data_dir, subdir), suffix='.xml') for subdir in subdirs]
    xml_files_dict = dict(ChainMap(*xml_files))

    # 使用tqdm显示处理进度
    xmlfiles_data_w_label = init(xml_files_dict, truth_file_path)
    for user_id in tqdm(list(xmlfiles_data_w_label.keys()), desc="Processing Files"):
        # 同一患者chunk1~chunk10的数据
        file_paths = xmlfiles_data_w_label[user_id]['data']
        data_label = xmlfiles_data_w_label[user_id]['label']
        processed_data = process_files(file_paths,stop_words,lemmatizer,data_label)
        all_processed_data.extend(processed_data)

    # 转换处理后的数据为DataFrame
    df = pd.DataFrame(all_processed_data)

    # # 显示处理后的数据
    # print(df)

    # 保存为CSV文件
    output_file_path = '../files/eRisk2018/processed_data_eRisk2017.csv'  # 2017数据集
    # output_file_path = '../files/eRisk2018/processed_data_eRisk2018.csv'  # 2018数据集
    df.to_csv(output_file_path, index=False)
    print(f"处理后的数据已保存到: {output_file_path}")
    ##################################################################################################


    # ######################################### 数据清理 #########################################
    # # 读取已经清理过的数据
    # # filenames = ['processed_data_eRisk2017.csv', 'processed_data_eRisk2018.csv']
    # filenames = ['processed_data_eRisk2018.csv',]
    # input_file_paths = ['../files/eRisk2018/{}'.format(filename) for filename in filenames]
    #
    # df = pd.read_csv(input_file_paths[0])
    #
    # # 使用 tqdm 显示进度条
    # tqdm.pandas(desc="Cleaning Text")
    #
    # # 对文本列（'Processed_Text'）和标题列（'Title'）进行进一步清理，并显示进度
    # df['Processed_Text'] = df['Processed_Text'].progress_apply(clean_text)
    # df['Title'] = df['Title'].progress_apply(clean_text)
    #
    # # 显示处理后的数据
    # print(df.head())
    #
    # # 保存处理后的数据
    # output_file_path = '../files/eRisk2018/final_cleaned_data_eRisk2018.csv'
    # df.to_csv(output_file_path, index=False)
    #
    # # 循环遍历列表中各个CSV文件名，并完成文件拼接
    # for i in range(1, len(input_file_paths)):
    #     df = pd.read_csv(input_file_paths[i])
    #     tqdm.pandas(desc="Cleaning Text")
    #     df['Processed_Text'] = df['Processed_Text'].progress_apply(clean_text)
    #     df['Title'] = df['Title'].progress_apply(clean_text)
    #     df.to_csv(output_file_path, index=False, header=False, mode='a+')
    #
    # print(f"处理后的数据已保存到: {output_file_path}")
    # ##################################################################################################