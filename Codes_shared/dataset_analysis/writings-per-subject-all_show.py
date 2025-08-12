#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, AutoMinorLocator

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))
sys.path.append(os.path.abspath('../..'))


def plot_writings_per_subject_all(file_path, bin_width=200, output_png=None):
    # 读表，只要前三列
    df = pd.read_excel(
        file_path,
        header=None,
        usecols=[0,1,2],
        names=['subject','writings','label']
    )
    # 丢弃全空行 & writings 为空的行
    df.dropna(how='all', inplace=True)
    df = df[df['subject'].notna() & df['writings'].notna() & df['label'].notna()]
    df['writings'] = df['writings'].astype(int)

    # 分箱
    max_w = df['writings'].max()
    bins = np.arange(0, max_w+bin_width, bin_width)
    if bins[-1] <= max_w:
        bins = np.append(bins, max_w+1)
    labels = [f'[{bins[i]},{bins[i+1]})' for i in range(len(bins)-1)]

    df['range'] = pd.cut(df['writings'], bins=bins, right=False, labels=labels)
    counts = df['range'].value_counts().reindex(labels).fillna(0).astype(int)
    cum_pct = counts.cumsum()/counts.sum()*100

    # 画图……
    fig, ax1 = plt.subplots(figsize=(6,4))
    bars = ax1.bar(labels, counts, color='#4C72B0', width=0.6)
    ax1.set_xlabel('Writings per Subject', fontsize=12)
    ax1.set_ylabel('Number of Subjects', fontsize=12)
    ax1.tick_params(axis='x', labelrotation=45, labelsize=10, direction='in')
    for lbl in ax1.get_xticklabels(): lbl.set_ha('right')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                 f'{bar.get_height()}', ha='center', va='bottom', fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(labels, cum_pct, color='#DD8452', marker='o', linewidth=2)
    ax2.set_ylabel('Cumulative %', fontsize=12)
    ax2.yaxis.set_major_formatter(PercentFormatter())
    ax2.tick_params(axis='y', labelsize=10, direction='in')
    for x,y in zip(labels, cum_pct):
        ax2.text(x, y+1, f'{y:.0f}%', ha='center', va='bottom', fontsize=9)

    for spine in ['top','right']:
        ax1.spines[spine].set_visible(False)
        ax2.spines[spine].set_visible(False)

    plt.title('Writings per Subject of Potential Patient in eRisk', fontsize=14, pad=10)
    plt.tight_layout()

    if output_png:
        plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()



def plot_writings_by_label_separate(
    file_path: str,
    bin_width: int = 200,
    output_png: str = None
):
    """
    分别为 label=0 和 label=1 的样本绘制独立的分箱柱状图 + 累计百分比折线图，
    两图并排显示，便于比较分布形态，而不因数量差异掩盖细节。
    """
    # 1. 读取 & 清洗
    df = pd.read_excel(
        file_path,
        header=None,
        usecols=[0,1,2],
        names=['subject','writings','label']
    )
    df.dropna(how='all', inplace=True)
    df = df[df['writings'].notna() & df['label'].notna()]
    df['writings'] = df['writings'].astype(int)
    df['label']    = df['label'].astype(int)

    # 2. 统一分箱
    max_w = df['writings'].max()
    bins = np.arange(0, max_w + bin_width, bin_width)
    if bins[-1] <= max_w:
        bins = np.append(bins, max_w + 1)
    labels = [f'[{bins[i]}, {bins[i+1]})' for i in range(len(bins)-1)]

    # 3. 为两组分别计算 counts 与 cum_pct
    data = {}
    for lbl in (0, 1):
        subset = df[df['label'] == lbl]
        cnts = subset['writings'].pipe(
            lambda s: pd.cut(s, bins=bins, right=False, labels=labels)
        ).value_counts().reindex(labels).fillna(0).astype(int)
        data[lbl] = {
            'counts': cnts.values,
            'cum_pct': cnts.cumsum() / cnts.sum() * 100
        }

    # 4. 创建两个并排子图
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, lbl in zip(axes, (0, 1)):
        counts = data[lbl]['counts']
        cum_pct = data[lbl]['cum_pct']

        # 柱状图
        bars = ax.bar(
            labels,
            counts,
            width=0.6,
            color='#4C72B0' if lbl==0 else '#DD8452',
            edgecolor='black'
        )

        # 折线图
        ax2 = ax.twinx()
        ax2.plot(
            labels, cum_pct,
            color='black',
            marker='o',
            linestyle='-',
            label='Cumulative %'
        )

        # 在柱顶标注
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2,
                h + max(counts)*0.01,
                f'{h}', ha='center', va='bottom', fontsize=9
            )
        # 在折线上标注百分比
        for x, y in zip(labels, cum_pct):
            ax2.text(
                x, y + 1.0,
                f'{y:.0f}%', ha='center', va='bottom', fontsize=8
            )

        # 轴标签与标题
        ax.set_title(f'label = {lbl}', fontsize=12)
        ax.set_xlabel('Writings per Subject', fontsize=11)
        if lbl == 0:
            ax.set_ylabel('Number of Subjects', fontsize=11)
        ax2.set_ylabel('Cumulative %', fontsize=11)

        # X 轴刻度：仅用 labelrotation，移除 ha
        ax.tick_params(
            axis='x',
            labelrotation=45,
            labelsize=9,
            direction='in'
        )
        # 单独设置水平对齐
        for lbl_txt in ax.get_xticklabels():
            lbl_txt.set_ha('right')

        # Y 轴刻度美化
        ax.tick_params(axis='y', labelsize=9, direction='in')
        ax2.tick_params(axis='y', labelsize=9, direction='in')
        ax2.yaxis.set_major_formatter(PercentFormatter())

        # 主次网格
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.grid(axis='y', which='major', linestyle='--', linewidth=0.7, alpha=0.7)
        ax.grid(axis='y', which='minor', linestyle=':', linewidth=0.5, alpha=0.5)

        # 去掉顶部/右侧脊线
        for spine in ['top','right']:
            ax.spines[spine].set_visible(False)
            ax2.spines[spine].set_visible(False)

    # 整体标题 & 紧凑布局
    fig.suptitle('Writings per Subject by Label in eRisk', fontsize=14, y=1.02)
    plt.tight_layout()

    # 保存 & 展示
    if output_png:
        plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()




if __name__ == '__main__':
    # —— 用户修改区 ——
    excel_path = '../files/forshow/eRisk2018-writings-per-subject-all-w-label.xlsx'  # 你的 Excel 文件

    out_file = './imgs/writings_distribution.png'  # 不需要保存可设为 None
    plot_writings_per_subject_all(
        file_path=excel_path,
        bin_width=200,
        output_png=out_file)

    out_file = './imgs/writings_by_label_separate.png'  # 不需要保存可设为 None
    plot_writings_by_label_separate(
        file_path=excel_path,
        bin_width=200,
        output_png=out_file)
