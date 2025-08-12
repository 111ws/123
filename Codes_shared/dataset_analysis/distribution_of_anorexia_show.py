#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

def plot_distribution_from_excel_thirdcol(
    file_path: str,
    output_png: str = None
):
    """
    从 Excel 的第3列读取类别数据，删除空行，统计每个类别的样本数并绘制美化柱状图。

    参数：
      file_path:  Excel 文件路径
      output_png: 如果不为 None，则保存图到该路径（PNG 格式，300dpi）
    """
    # —— 1. 读取前3列，手动命名，避免把空白行或其他列也读进来 ——
    df = pd.read_excel(
        file_path,
        header=None,
        usecols=[0, 1, 2],
        names=['subject', 'writings', 'label']
    )

    # —— 2. 删除全空行 & “label” 为空的行 ——
    df.dropna(how='all', inplace=True)
    df = df[df['subject'].notna() & df['writings'].notna() & df['label'].notna()]

    # 2. 统计每个类别的样本数
    counts = df['label'].astype(str).value_counts().sort_index()
    categories = counts.index.astype(str)
    samples = counts.values

    # 2. 创建画布
    fig, ax = plt.subplots(figsize=(6, 4))  # 6x4 英寸，符合论文宽度

    # 3. 绘制柱状图
    bars = ax.bar(categories, samples, width=0.6)

    # 4. 标题与坐标轴
    ax.set_title('Distribution of Sample Categories', fontsize=16, pad=12)
    ax.set_xlabel('Categories', fontsize=14, labelpad=8)
    ax.set_ylabel('Number of Samples', fontsize=14, labelpad=8)

    # 5. 刻度与网格
    ax.tick_params(axis='both', which='major', labelsize=12, direction='in')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis='y', which='minor', length=4, color='gray')
    ax.grid(axis='y', which='major', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.grid(axis='y', which='minor', linestyle=':', linewidth=0.5, alpha=0.5)

    # 6. 去除顶部和右侧坐标轴线
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 7. 在柱子上添加数据标签
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f'{int(h)}',
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 6),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=12
        )

    # 9. 紧凑布局 & 保存
    plt.tight_layout()
    # 保存 & 显示
    if output_png:
        plt.savefig(output_png, dpi=300, bbox_inches='tight')
        # plt.savefig('distribution_beautified.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    # —— 用户修改区 —— 
    excel_path   = '../files/forshow/eRisk2018-writings-per-subject-all-w-label.xlsx'  # 你的 Excel 文件
    out_file     = './imgs/distribution.png'  # 保存输出图的文件名（可改为 None 表示不保存）
    
    # ——————————————————
    plot_distribution_from_excel_thirdcol(
        file_path=excel_path,
        output_png=out_file
    )