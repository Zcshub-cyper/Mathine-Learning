import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==================== 数据准备 ====================
# 直接使用之前计算的分项成本数据（无需依赖外部文件）
cost_data = {
    "成本类型": ["启动成本", "能源成本", "碳成本", "等待成本", "迟到成本"],
    "新能源车": [4000.00, 1925.94, 382.43, 841.66, 7923.13],
    "燃油车": [20400.00, 24304.40, 5287.40, 174.25, 386.09]
}
df = pd.DataFrame(cost_data)

# ==================== 可视化配置 ====================
# 解决中文显示问题（Windows系统用SimHei，Mac用Arial Unicode MS）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示异常

# 设置画布大小
plt.figure(figsize=(12, 6))

# 定义柱状图参数
x = np.arange(len(df["成本类型"]))  # X轴刻度位置
bar_width = 0.35  # 单柱宽度

# ==================== 绘制柱状图 ====================
# 新能源车柱子（左侧）
bars_ev = plt.bar(
    x - bar_width/2,
    df["新能源车"],
    width=bar_width,
    label="新能源车",
    color="#2E86C1",  # 深蓝色
    edgecolor="white",
    linewidth=0.7
)

# 燃油车柱子（右侧）
bars_fuel = plt.bar(
    x + bar_width/2,
    df["燃油车"],
    width=bar_width,
    label="燃油车",
    color="#E74C3C",  # 深红色
    edgecolor="white",
    linewidth=0.7
)

# ==================== 图表美化 ====================
# 添加标题和轴标签
plt.title("问题二新能源与燃油车成本结构对比", fontsize=16, fontweight="bold", pad=20)
plt.xlabel("成本类型", fontsize=12, labelpad=10)
plt.ylabel("成本金额（元）", fontsize=12, labelpad=10)

# 设置X轴刻度标签
plt.xticks(x, df["成本类型"], fontsize=11)
plt.yticks(fontsize=10)

# 添加图例
plt.legend(loc="upper right", fontsize=11, framealpha=0.9)

# 添加网格线（仅Y轴）
plt.grid(axis="y", linestyle="--", alpha=0.7, linewidth=0.5)

# 在柱子顶部添加数值标签
def add_value_labels(bars):
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2,
            height + max(df["新能源车"].max(), df["燃油车"].max())*0.02,  # 偏移量
            f"{height:,.0f}",  # 千位分隔符+整数格式
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="semibold"
        )

add_value_labels(bars_ev)
add_value_labels(bars_fuel)

# 调整布局并保存
plt.tight_layout()
plt.savefig(
    "车辆成本结构对比.png",
    dpi=300,          # 高清分辨率
    bbox_inches="tight"  # 去除多余白边
)
plt.show()