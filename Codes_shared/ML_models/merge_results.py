import pandas as pd
import numpy as np

def merge_model_results(file_paths):
    """
    合并多个模型结果，并根据 'idx' 列进行对齐。
    :param file_paths: 各个模型结果文件路径的列表
    :return: 合并后的 DataFrame
    """
    merged_df = None

    for file_path in file_paths:
        # 读取每个模型结果的 Excel 文件
        df = pd.read_excel(file_path)

        # 获取方法名（文件名去除路径和扩展名）
        method_name = file_path.split('/')[-1].split('_')[0]  # 假设方法名在文件名中，例如 svm_results.xlsx -> svm
        print(f"Processing {method_name}...")

        # 重命名 'pred' 为 'pred_method_name'，例如 'pred_svm'
        df.rename(columns={'pred': f'pred_{method_name}'}, inplace=True)

        # 拼接 'prob_0' 和 'prob_1' 为一个新的列 'probs_method_name'
        df[f'logits_{method_name}'] = df.apply(lambda row: [row['prob_0'], row['prob_1']], axis=1)

        # 删除原来的 'prob_0' 和 'prob_1' 列
        df.drop(['prob_0', 'prob_1'], axis=1, inplace=True)

        # 合并到主 DataFrame
        if merged_df is None:
            merged_df = df
        else:
            # 使用 'idx' 列进行对齐合并
            merged_df = pd.merge(merged_df, df[['idx', f'pred_{method_name}', f'logits_{method_name}']], on='idx', how='outer')

    return merged_df

# 示例：合并多个模型结果
file_paths = [
    './models/original_data/vec_size_16/linear_results.xlsx',
    './models/original_data/vec_size_16/adaboost_results.xlsx',
    './models/original_data/vec_size_16/randomforest_results.xlsx',
    './models/original_data/vec_size_16/svm_results.xlsx',
]

merged_df = merge_model_results(file_paths)

# 保存合并后的结果到新的 Excel 文件
merged_df.to_excel('./merged_results.xlsx', index=False)

print("Merged results saved to 'merged_results.xlsx'.")
