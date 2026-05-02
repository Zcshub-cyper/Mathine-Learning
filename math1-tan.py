import matplotlib.pyplot as plt
import pandas as pd

# ==================== 数据准备 ====================
# 问题一计算结果（单位：kg）
carbon_data = {
    "车型": ["新能源车", "燃油车"],
    "碳排放量": [588.35 , 8134.47]
}
df = pd.DataFrame(carbon_data)

# ==================== 可视化配置 ====================
# 解决中文显示问题
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示异常

# 设置画布大小
plt.figure(figsize=(8, 6))

# ==================== 绘制柱状图 ====================
bars = plt.bar(
    df["车型"],
    df["碳排放量"],
    color=["#2E86C1", "#E74C3C"],  # 蓝-红对比色
    width=0.6,
    edgecolor="white",
    linewidth=1
)

# ==================== 图表美化 ====================
# 标题与坐标轴
plt.title("问题二各车型碳排放贡献", fontsize=16, fontweight="bold", pad=20)
plt.xlabel("车型", fontsize=12, labelpad=10)
plt.ylabel("碳排放量（kg）", fontsize=12, labelpad=10)

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 200,  # 向上偏移200kg
        f"{height:.0f} kg",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="semibold"
    )

# 网格线（仅Y轴）
plt.grid(axis="y", linestyle="--", alpha=0.6, linewidth=0.5)

# 调整Y轴范围（留出顶部空间）
plt.ylim(0, max(df["碳排放量"]) * 1.15)

# ==================== 保存与展示 ====================
plt.tight_layout()
plt.savefig(
    "问题一各车型碳排放贡献.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()