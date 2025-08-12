import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes,mark_inset
from sklearn.preprocessing import LabelBinarizer
from itertools import cycle
from scipy.stats import wilcoxon
import seaborn as sns
from scipy.stats import wilcoxon
import itertools
from statannotations.Annotator import Annotator



def parse_logits(logits):
    """
    解析字符串形式的浮动数值数组，将其转换为数值数组。
    参数:
        logits (str): 字符串格式的浮动数值数组，例如 "[0.8, 0.2]"
    返回:
        np.array: 浮动数值数组，例如 [0.8, 0.2]
    """
    logits = logits.strip('[]').split(',')  # 去掉字符串两端的中括号并以逗号分割
    return np.array([float(x) for x in logits])  # 转为浮动数值数组


def calculate_metrics(y_true, y_pred):
    """
    计算并返回准确率、精度、召回率和F1分数。
    参数:
        y_true (array): 真实标签
        y_pred (array): 预测标签
    返回:
        dict: 包含 accuracy, precision, recall 和 fscore 的字典
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    fscore = f1_score(y_true, y_pred)

    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'fscore': fscore}


def plot_comparison(metrics_df):
    """
    绘制同一指标下不同方法的对比柱状图，并在柱子上显示数值。
    参数:
        metrics_df (pd.DataFrame): 存储不同方法指标的DataFrame，包括 accuracy, precision, recall, fscore。
    """
    # 将数据转换为适合绘制的长格式
    metrics_df = metrics_df.reset_index().melt(id_vars=['index'], value_vars=['accuracy', 'precision', 'recall', 'fscore'],
                                                var_name='Metric', value_name='Score')
    metrics_df.rename(columns={'index': 'Method'}, inplace=True)

    # 绘制柱状图
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x='Metric', y='Score', hue='Method', data=metrics_df)
    plt.title('Comparison of Metrics for Different Methods')
    plt.ylabel('Score')
    plt.xlabel('Metric')

    # 为每个柱子添加数值标签
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.3f}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center',
                    fontsize=10, color='black',
                    xytext=(0, 8), textcoords='offset points')

    plt.tight_layout()
    plt.savefig('methods_comparison_with_values.jpg', dpi=300)  # 保存为图片
    plt.show()


def plot_roc_curve(fpr, tpr, roc_auc, auc_ci, methods):
    """
    绘制并保存ROC曲线，显示AUC和95% CI。
    参数:
        fpr (dict): 假阳性率
        tpr (dict): 真阳性率
        roc_auc (dict): AUC值
        auc_ci (dict): 95%置信区间字典
        methods (list): 方法名称列表
    """
    plt.figure(figsize=(8, 6))
    fig, ax = plt.subplots()
    colors = ['b', 'g', 'r', 'c', 'm'] if len(methods)<=5 else cycle(['b', 'g', 'r', 'c', 'm'])

    for method, color in zip(methods, colors):
        lower, upper = auc_ci[method]
        plt.plot(fpr[method], tpr[method], color=color, lw=2,
                 label=f'{method} (AUC: {roc_auc[method]:.4f}, 95% CI: ({lower:.3f}-{upper:.3f}))')

    axins = ax.inset_axes((0.2, 0.35, 0.75, 0.45))  # （x0, y0, width, height）
    axins.set_xlim(0.0, 0.2)
    axins.set_ylim(0.85, 1.005)
    mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec='r', lw=0.5)
    for method, color in zip(methods, colors):
        axins.plot(fpr[method], tpr[method], color=color, lw=2, )

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve for Each Method')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve_with_95CI.jpg', dpi=300)  # 保存为图片
    plt.show()


# def plot_roc_curve(fpr, tpr, roc_auc, auc_ci, methods):
#     """
#     绘制临床环境中的ROC曲线，显示AUC值和95%置信区间
#     参数:
#         fpr (dict): 假阳性率字典
#         tpr (dict): 真阳性率字典
#         roc_auc (dict): AUC值字典
#         auc_ci (dict): 95%置信区间字典，格式为{'method': (lower, upper)}
#         methods (list): 方法名称列表
#     """
#     # 设置专业期刊风格
#     rcParams.update({
#         'font.family': 'sans-serif',
#         'font.sans-serif': ['Arial'],
#         'font.size': 10,
#         'axes.titlesize': 12,
#         'axes.labelsize': 11,
#         'xtick.labelsize': 9,
#         'ytick.labelsize': 9,
#         'legend.fontsize': 9,
#         'figure.dpi': 300
#     })
#
#     plt.figure(figsize=(6, 5))
#
#     # 专业调色板 (临床风格)
#     colors = {
#         'ResNet-LSTM': '#1f77b4',  # 深蓝
#         'SlowFast': '#ff7f0e',  # 橙色
#         'Swin-T': '#2ca02c',  # 绿色
#         'TTESlowFast': '#d62728'  # 红色
#     }
#
#     # 线型设置
#     line_styles = {
#         'ResNet-LSTM': '-',
#         'SlowFast': '--',
#         'Swin-T': '-.',
#         'TTESlowFast': ':'
#     }
#
#     # 绘制对角线参考线
#     plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6)
#
#     # 绘制每条ROC曲线
#     for method in methods:
#         # 格式化置信区间
#         ci_lower, ci_upper = auc_ci[method]
#         ci_str = f"95% CI: {ci_lower:.4f}-{ci_upper:.4f}"
#
#         # 绘制曲线
#         plt.plot(fpr[method], tpr[method],
#                  color=colors.get(method, '#333333'),
#                  linestyle=line_styles.get(method, '-'),
#                  lw=2,
#                  label=f'{method} (AUC = {roc_auc[method]:.4f}, {ci_str})')
#
#     # 设置坐标轴范围
#     plt.xlim([0.0, 1.0])
#     plt.ylim([0.0, 1.05])
#
#     # 添加标签和标题
#     plt.xlabel('False Positive Rate', fontweight='bold')
#     plt.ylabel('True Positive Rate', fontweight='bold')
#     plt.title('ROC for each method in the actual clinical environment',
#               fontsize=12, fontweight='bold', pad=12)
#
#     # 添加网格
#     plt.grid(True, linestyle='--', alpha=0.3, which='both')
#
#     # 添加图例（右下角）
#     plt.legend(loc="lower right", frameon=True,
#                facecolor='white', framealpha=0.8,
#                edgecolor='#DDDDDD')
#
#     # 添加左上角文本
#     plt.text(0.02, 0.98, 'Superior Performance',
#              fontsize=9, fontweight='bold',
#              ha='left', va='top', transform=plt.gca().transAxes)
#
#     # 调整布局
#     plt.tight_layout(pad=2.0)
#
#     # 保存高质量图片
#     plt.savefig('roc_curve_with_95CI.jpg', dpi=300, bbox_inches='tight')
#     plt.show()



# 绘制显著性验证箱线图
def significance_test(data, methods):
    """
    进行方法之间的两两显著性验证，并绘制箱线图，标注显著性结果。
    参数:
        data (pd.DataFrame): 包含每个方法预测结果的数据，包含每个样本的预测标签
        methods (list): 方法名称列表
    """
    # 获取每个方法的预测结果
    method_preds = {method: data[method].values for method in methods}

    # 检查是否正确获取数据
    for method in methods:
        print(f"Checking data for {method}: {data[method].shape}")
        if data[method].isnull().sum() > 0:
            print(f"Warning: {method} contains missing values")

    # 生成方法之间的两两组合
    pairs = list(itertools.combinations(methods, 2))

    # 用于存储每对方法的显著性结果
    significance_results = {}

    # 遍历每对方法
    for method1, method2 in pairs:
        preds1 = method_preds[method1]
        preds2 = method_preds[method2]

        # Wilcoxon 检验：对每个样本的预测结果进行比较
        stat, p_val = wilcoxon(preds1, preds2)
        significance_results[(method1, method2)] = p_val

    # 显示显著性结果
    for pair, p_val in significance_results.items():
        method1, method2 = pair
        print(f"Wilcoxon test p-value between {method1} and {method2}: {p_val:.4f}")

    # 为了可视化准备数据
    pred_data = []
    method_data = []

    for method in methods:
        if len(data[method]) > 0:
            pred_data += method_preds[method].tolist()  # 添加每个方法的预测结果
            method_data += [method] * len(data)  # 每个预测结果对应的方法

    data_dict = {"Methods": method_data, "Predictions": pred_data}
    data_df = pd.DataFrame(data_dict)

    # 绘制箱线图并进行显著性测试
    fig, axs = plt.subplots(figsize=(8, 6), dpi=300, facecolor="w")
    ax = sns.boxplot(data=data_df, x="Methods", y="Predictions", order=methods, ax=axs, palette='muted')

    # 设置标题、标签等
    ax.set_title("Significance Test (Prediction Comparison)", fontsize=16)
    ax.set_ylabel("Absolute value of classification error", fontsize=14)
    ax.set_xlabel("Methods", fontsize=14)

    # 调整箱线图的样式
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.tick_params(axis='both', which='minor', labelsize=10)

    # 增加网格线和透明度
    ax.grid(True, linestyle='--', alpha=0.7)

    # 使用statannotations进行显著性测试
    annotator = Annotator(ax, pairs, data=data_df, x="Methods", y="Predictions", order=methods)
    annotator.configure(test='Wilcoxon', text_format='star', line_height=0.03, line_width=1)
    annotator.apply_and_annotate()

    # 增加显著性标注的美化
    for label in ax.get_xticklabels():
        label.set_rotation(45)  # 设置X轴标签旋转角度，避免重叠

    # 调整布局，使显著性标注不会遮挡数据点
    plt.tight_layout()  # 自动调整布局
    plt.savefig('prediction_significance_test_with_pvalues.jpg', dpi=300)  # 保存为图片
    plt.show()



def main():
    ##################################### 各方法预测结果预处理 #####################################
    # 加载数据
    data = pd.read_excel('./all_results_ourmethods.xlsx')

    # 提取各方法的预测和logits
    methods = ['pred_roberta', 'pred_roberta_w_mamba', 'pred_our']
    logits_methods = ['logits_roberta', 'logits_roberta_w_mamba', 'logits_our']

    # 计算每个方法的准确率、精度、召回率和F1分数
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'fscore': []}
    results = {}

    for method, logits_method in zip(methods, logits_methods):
        # 获取真实标签和预测标签
        y_true = data['label'].values.astype(int)  # 标签
        y_pred = data[method].values.astype(int)  # 预测标签

        # 计算每个方法的指标
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        fscore = f1_score(y_true, y_pred)

        # 存储指标
        metrics['accuracy'].append(accuracy)
        metrics['precision'].append(precision)
        metrics['recall'].append(recall)
        metrics['fscore'].append(fscore)
        results[method] = {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'fscore': fscore}

        print(f"{method}: Accuracy = {accuracy:.4f}, Precision = {precision:.4f}, Recall = {recall:.4f}, F1-Score = {fscore:.4f}")
    ######################################################################################################



    ##################################### 显示准确率、精度、召回率和F1分数 #####################################
    # 转换为DataFrame进行绘制
    metrics_df = pd.DataFrame(metrics, index=methods)

    # 绘制各方法的指标对比图
    plot_comparison(metrics_df)
    ######################################################################################################



    ##################################### 显示ROC曲线-以方法为曲线数据 #####################################
    # 计算每个方法的ROC曲线
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)  # 将标签二值化

    # 计算每个方法的ROC曲线
    for method, logits_method in zip(methods, logits_methods):
        logits_str = data[logits_method]  # 获取logits的字符串形式
        y_score = np.array([parse_logits(logits) for logits in logits_str])  # 将logits字符串解析为浮动数值数组

        # 计算每个样本的预测分数（假设为第二个值，即[prob_class_0, prob_class_1]）
        y_score = y_score[:, 1]  # 假设第二个数值是属于类1的概率

        # 计算ROC曲线
        fpr[method], tpr[method], _ = roc_curve(y_true_bin, y_score)
        roc_auc[method] = auc(fpr[method], tpr[method])

    # 计算95% CI
    auc_ci = {}
    for method in methods:
        auc_value = roc_auc[method]
        # 使用标准误差计算95% CI：1.96 * SE
        se = np.sqrt((auc_value * (1 - auc_value)) / len(y_true))  # 标准误差
        lower = auc_value - 1.96 * se
        upper = auc_value + 1.96 * se
        auc_ci[method] = [lower, upper]

    # 绘制ROC曲线
    plot_roc_curve(fpr, tpr, roc_auc, auc_ci, methods)
    ######################################################################################################



    # ################################## 显著性验证与绘制图像 ##################################
    # # 显著性验证（比较方法之间的准确率）
    # accuracy_values = [results[method]['accuracy'] for method in methods]
    #
    # # 使用Wilcoxon检验进行显著性比较
    # stat, p_val = wilcoxon(accuracy_values)  # 使用Wilcoxon检验比较不同方法的准确率
    # print(f"Wilcoxon test p-value for accuracy: {p_val:.4f}")
    #
    # # 进行显著性检验
    # significance_test(data, methods)
    # ###########################################################################################


if __name__ == "__main__":
    main()
