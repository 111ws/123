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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from wordcloud import WordCloud, STOPWORDS
from tqdm import tqdm
from lxml import etree
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor, as_completed
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))
from base.fileopts import get_filedirdict, split_filepath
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


def show_histogram_of_word_length(processed_texts, out_img='./imgs/Histogram_of_word_length.jpg'):
    # ### 统计单词情况
    wordlen_dict = dict()
    for processed_text in processed_texts:
        words = processed_text.split()
        for word in words:
            if word.find('/') < 0:
                wordlen = len(word)
                if wordlen not in wordlen_dict.keys():
                    wordlen_dict[wordlen] = 0
                wordlen_dict[wordlen] = wordlen_dict[wordlen] + 1
            else:
                subwords = word.split('/')
                for subword in subwords:
                    wordlen = len(subword)
                    if wordlen not in wordlen_dict.keys():
                        wordlen_dict[wordlen] = 0
                    wordlen_dict[wordlen] = wordlen_dict[wordlen] + 1

    sorted_wordlen_dict = sorted(wordlen_dict.items(), key=lambda x: x[0])

    print(sorted_wordlen_dict)
    #
    # # sorted_wordlen_dict = [(0, 227847), (1, 6337355), (2, 7045654), (3, 7084915), (4, 6647572), (5, 3848525), (6, 2815507), (7, 2332371), (8, 1474329), (9, 995292), (10, 644469), (11, 346848), (12, 176292), (13, 101929), (14, 47367), (15, 24141), (16, 16382), (17, 10477), (18, 7228), (19, 4868), (20, 4076), (21, 3232), (22, 2182), (23, 2055), (24, 1515), (25, 1399), (26, 1026), (27, 994), (28, 1027), (29, 827), (30, 725), (31, 558), (32, 702), (33, 415), (34, 696), (35, 450), (36, 461), (37, 307), (38, 340), (39, 383), (40, 393), (41, 301), (42, 259), (43, 251), (44, 289), (45, 387), (46, 261), (47, 271), (48, 281), (49, 253), (50, 189), (51, 151), (52, 112), (53, 135), (54, 125), (55, 141), (56, 112), (57, 117), (58, 121), (59, 117), (60, 139), (61, 112), (62, 101), (63, 92), (64, 118), (65, 123), (66, 105), (67, 73), (68, 70), (69, 70), (70, 61), (71, 72), (72, 56), (73, 51), (74, 41), (75, 47), (76, 37), (77, 43), (78, 36), (79, 36), (80, 36), (81, 32), (82, 14), (83, 21), (84, 18), (85, 22), (86, 25), (87, 23), (88, 11), (89, 26), (90, 14), (91, 16), (92, 11), (93, 21), (94, 10), (95, 9), (96, 19), (97, 13), (98, 10), (99, 15), (100, 11), (101, 7), (102, 16), (103, 6), (104, 8), (105, 5), (106, 1), (107, 7), (108, 3), (109, 5), (110, 6), (111, 12), (112, 2), (113, 4), (114, 3), (115, 4), (116, 1), (117, 1), (118, 1), (119, 1), (120, 1), (121, 2), (122, 1), (123, 2), (125, 4), (126, 2), (127, 5), (128, 7), (129, 1)]

    # 解包
    lengths = []
    counts = []
    for wordlen, wordnum in sorted_wordlen_dict:
        if wordlen <= 20 and wordlen >= 1:
            lengths.append(wordlen)
            counts.append(wordnum)
    #
    #
    #
    # lengths, counts = zip(*sorted_wordlen_dict)

    fig, ax = plt.subplots(figsize=(6, 4))

    # 画条形图
    bars = ax.bar(lengths, counts, width=0.8, edgecolor='black', alpha=0.8)

    # 标题/轴标签
    ax.set_title('Histogram of Word Length Distribution in eRisk Dataset', fontsize=14, pad=12)
    ax.set_xlabel('Word Length (characters)', fontsize=12, labelpad=8)
    ax.set_ylabel('Frequency', fontsize=12, labelpad=8)

    # 仅在实际的数据点上画刻度，不用 MultipleLocator(1)
    ax.set_xticks(lengths)
    ax.set_xticklabels(lengths, rotation=45, ha='right', fontsize=10)
    ax.tick_params(axis='y', labelsize=10, direction='in')

    # 网格 & 去脊线
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(axis='y', which='major', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.grid(axis='y', which='minor', linestyle=':', linewidth=0.5, alpha=0.5)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    # 柱顶标注
    ymax = max(counts)
    # 4. 条顶仅标注“高于 5% 最大值”的那些条
    threshold = ymax * 0.05
    for x, y in zip(lengths, counts):
        if y >= threshold:
            ax.text(
                x,
                y + ymax * 0.01,
                f'{y:,}',
                ha='center',
                va='bottom',
                fontsize=9
            )


    # ymax = max(counts)
    # for x, y in zip(lengths, counts):
    #     ax.text(x, y + ymax * 0.01, f'{y:,}', ha='center', va='bottom', fontsize=9)

    # 7. 紧凑布局 & 显示
    plt.tight_layout()
    plt.savefig(out_img, dpi=300)
    plt.show()



def show_wordcloud(processed_texts, output_png="./imgs/eRisk.jpg"):
    #### 生成词云
    all_text = ' '.join(copy.deepcopy(processed_texts))

    # 构造一个圆形 mask
    N = 600
    x, y = np.ogrid[:N, :N]
    center = (N // 2, N // 2)
    radius = N // 2
    circle_mask = ((x - center[0]) ** 2 + (y - center[1]) ** 2) <= radius ** 2

    wc1 = WordCloud(
        width=N, height=N,
        background_color='white',
        mask=circle_mask,
        colormap='plasma',  # 渐变色方案，可换成 'viridis','magma','coolwarm' 等
        contour_width=3,  # 轮廓线粗细
        contour_color='steelblue',  # 轮廓线颜色
        stopwords=STOPWORDS,
        max_words=100,
        random_state=42
    ).generate(all_text)

    plt.figure(figsize=(6, 6))
    plt.imshow(wc1, interpolation='bilinear')
    plt.axis('off')
    plt.title('Circular Plasma WordCloud', fontsize=14)
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()





if __name__ == '__main__':
    # 初始化停用词和词形还原器
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    ######################################## 数据可视化 #########################################
    # 读取已经清理过的数据
    filenames = ['original_data_eRisk2018-len512.csv', 'original_data_eRisk2019-len512.csv']
    input_file_paths = ['../files/forshow/{}'.format(filename) for filename in filenames]
    
    processed_texts = []
    processed_text_idx = 3
    for input_file_path in input_file_paths:
        datainfos, datatag = read_from_excel(input_file_path,tagline_idx=0,datatag_dis=1)
        for datainfo in datainfos:
            textstr = datainfo[processed_text_idx]
            if textstr is not None:
                if len(textstr)>1:
                    processed_texts.append(textstr)

    show_wordcloud(processed_texts, output_png="./imgs/eRisk-new.jpg")

    show_histogram_of_word_length(processed_texts, out_img='./imgs/Histogram_of_word_length.jpg')

    ##################################################################################################