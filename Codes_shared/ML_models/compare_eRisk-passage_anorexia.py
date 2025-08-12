import os
import re
import sys
import csv
import copy
import nltk
import joblib
import numpy as np
import pandas as pd
from nltk.tokenize import word_tokenize
from gensim.models import word2vec

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))



def total_vector(words, model, vector_size=256):
    vec = np.zeros(vector_size).reshape((1, vector_size))
    for word in words:
        try:
            vec += model.wv[word].reshape((1, vector_size))
        except KeyError:
            continue
    return vec


def load_data_label(files_rootdir, datatype, subdatasets, model_word2vec_path, vector_size=256):
    texts = []
    labels = []
    filenames = ['{}_{}.csv'.format(datatype, subset) for subset in subdatasets]
    input_file_paths = [os.path.join(files_rootdir, filename) for filename in filenames]

    for input_file_path in input_file_paths:
        df = pd.read_csv(input_file_path)
        texts += copy.deepcopy(df['Processed_Text'].values.tolist())
        labels += copy.deepcopy(df['Label'].values.tolist())

    sentences = [word_tokenize(str(text)) for text in texts]
    labels = [int(str(label)) for label in labels]

    model_word2vec = word2vec.Word2Vec.load(model_word2vec_path)
    data_vec = np.concatenate(
        [total_vector(words, model_word2vec, vector_size=vector_size) for words in sentences],
        axis=0
    )

    return data_vec, labels


def ML_models_worker(model_path, datasets, files_rootdir, datatype, word2vec_model,
                     mode='train', vector_size=256, model_train=None):

    subdatasets = datasets[mode]
    method_str = os.path.basename(model_path).split('_')[0]

    if mode == 'train':
        print('Load data...')
        train_vec, labels = load_data_label(
            files_rootdir=files_rootdir,
            datatype=datatype,
            subdatasets=subdatasets,
            model_word2vec_path=word2vec_model,
            vector_size=vector_size
        )
        print('Load data done.')
        print(f'Model {method_str} train....')
        model_train.fit(train_vec, labels)
        print(f'Model {method_str} train done.')
        joblib.dump(model_train, model_path)

    elif mode == 'test':
        # 1) 加载模型与数据
        model_test = joblib.load(model_path)
        print('Load data...')
        test_vec, labels = load_data_label(
            files_rootdir=files_rootdir,
            datatype=datatype,
            subdatasets=subdatasets,
            model_word2vec_path=word2vec_model,
            vector_size=vector_size
        )
        print('Load data done.')
        print(f'Model {method_str} test....')

        # 2) 预测标签
        preds = model_test.predict(test_vec)
        accuracy = np.mean(preds == labels)
        print(f'Model {method_str} test done.')
        print(f'datatype:{datatype}, method:{method_str}, accuracy:{accuracy:.4f}')

        # 3) 获取概率或分数
        if hasattr(model_test, 'predict_proba'):
            probs = model_test.predict_proba(test_vec)  # shape (n_samples, n_classes)
        else:
            # 比如 SVC 若用 decision_function
            try:
                scores = model_test.decision_function(test_vec)
                # 对于二分类，decision_function 可能返回 (n,)，我们转成两列
                if scores.ndim == 1:
                    # 将分数映射为伪概率（softmax）
                    from scipy.special import softmax
                    probs = softmax(np.vstack([-scores, scores]).T, axis=1)
                else:
                    # 多分类直接 softmax
                    from scipy.special import softmax
                    probs = softmax(scores, axis=1)
            except Exception:
                # 如果都不行，就填 0
                n_samples = len(labels)
                n_classes = getattr(model_test, 'n_classes_', 2)
                probs = np.zeros((n_samples, n_classes))

        # 4) 构建 DataFrame 并输出到 Excel
        idxs = list(range(len(labels)))
        data = {
            'idx': idxs,
            'label': labels,
            'pred': preds.tolist()
        }
        n_classes = probs.shape[1]
        for c in range(n_classes):
            data[f'prob_{c}'] = probs[:, c].tolist()

        df = pd.DataFrame(data)
        # 输出路径：与模型同目录，文件名为 方法名_results.xlsx
        out_dir = os.path.dirname(model_path)
        os.makedirs(out_dir, exist_ok=True)
        out_excel = os.path.join(out_dir, f'{method_str}_results.xlsx')
        # df.to_excel(out_excel, index=False, encoding='utf-8-sig')
        df.to_excel(out_excel, index=False)
        print(f"Saved detailed results to {out_excel}")


if __name__ == '__main__':
    # ===================== 基本配置 =====================
    datatype = 'original_data'
    vector_size = 16
    word2vec_model = f'./models/{datatype}/vec_size_{vector_size}/word2vec_eRisk-len512.model'
    datasets = {
        'train': ['eRisk2018-len512', ],
        'test':  ['eRisk2019-len512', ],
    }
    files_rootdir = '../files'

    # ———— SVM ————
    from sklearn.svm import SVC
    method = 'svm'
    model_path = f'./models/{datatype}/vec_size_{vector_size}/{method}_eRisk2018-len512.pkl'
    # 训练
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='train', vector_size=vector_size,
        model_train=SVC(kernel='rbf', probability=True)  # probability=True 用于 predict_proba
    )
    # 测试
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='test', vector_size=vector_size
    )

    # ———— AdaBoost ————
    from sklearn.ensemble import AdaBoostClassifier
    method = 'adaboost'
    model_path = f'./models/{datatype}/vec_size_{vector_size}/{method}_eRisk2018-len512.pkl'
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='train', vector_size=vector_size,
        model_train=AdaBoostClassifier(n_estimators=100, algorithm="SAMME", random_state=0)
    )
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='test', vector_size=vector_size
    )

    # ———— LogisticRegression ————
    from sklearn.linear_model import LogisticRegression
    method = 'linear'
    model_path = f'./models/{datatype}/vec_size_{vector_size}/{method}_eRisk2018-len512.pkl'
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='train', vector_size=vector_size,
        model_train=LogisticRegression(max_iter=1000)
    )
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='test', vector_size=vector_size
    )

    # ———— RandomForestClassifier ————
    from sklearn.ensemble import RandomForestClassifier
    method = 'randomforest'
    model_path = f'./models/{datatype}/vec_size_{vector_size}/{method}_eRisk2018-len512.pkl'
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='train', vector_size=vector_size,
        model_train=RandomForestClassifier()
    )
    ML_models_worker(
        model_path, datasets, files_rootdir, datatype, word2vec_model,
        mode='test', vector_size=vector_size
    )
