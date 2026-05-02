import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# 八个测试样本的预测结果
data_points = [
    ("s1", 0.80, "+"),
    ("s2", 0.70, "+"),
    ("s3", 0.56, "-"),
    ("s4", 0.50, "+"),
    ("s5", 0.50, "-"),
    ("s6", 0.30, "+"),
    ("s7", 0.20, "-"),
    ("s8", 0.15, "-")
]

# 提取真实标签和预测概率
y_true = []
y_scores = []

for _, score, label in data_points:
    y_true.append(1 if label == "+" else 0)  # "+"转为1，"-"转为0
    y_scores.append(score)

# 转换为numpy数组
y_true = np.array(y_true)
y_scores = np.array(y_scores)

# 计算ROC曲线
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# 绘制ROC曲线
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.5f})')
plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--', label='随机分类器')

# 标记关键阈值点
for i, (x, y, thresh) in enumerate(zip(fpr, tpr, thresholds)):
    plt.scatter(x, y, color='red', s=50, zorder=5)
    if i < len(thresholds) - 1:  # 不标记最后一个点(0,0)
        plt.annotate(f'θ={thresh:.2f}', (x, y), xytext=(5, 5), 
                     textcoords='offset points', fontsize=9)

plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xlabel('假正例率 (FPR)')
plt.ylabel('真正例率 (TPR)')
plt.title('八个测试样本的ROC曲线')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 打印AUC值和ROC曲线上的点
print("=" * 50)
print("八个测试样本的ROC曲线分析")
print("=" * 50)
print(f"样本数量: {len(y_true)}")
print(f"正例数量: {np.sum(y_true == 1)}")
print(f"负例数量: {np.sum(y_true == 0)}")
print(f"AUC值: {roc_auc:.5f}")
print("\nROC曲线上的点:")
print("-" * 40)
print("阈值  | FPR  | TPR  | 坐标点")
print("-" * 40)
for i, (thresh, fpr_val, tpr_val) in enumerate(zip(thresholds, fpr, tpr)):
    print(f"{thresh:.2f} | {fpr_val:.2f} | {tpr_val:.2f} | ({fpr_val:.2f}, {tpr_val:.2f})")

# 使用梯形法则计算AUC验证
print("\n梯形法则验证AUC:")
print("-" * 40)
total_area = 0
for i in range(1, len(fpr)):
    width = fpr[i] - fpr[i-1]
    avg_height = (tpr[i] + tpr[i-1]) / 2
    area = width * avg_height
    total_area += area
    print(f"从({fpr[i-1]:.2f},{tpr[i-1]:.2f})到({fpr[i]:.2f},{tpr[i]:.2f}): 面积={area:.4f}")

print(f"AUC = 曲线下面积 = {total_area:.5f}")
print("=" * 50)