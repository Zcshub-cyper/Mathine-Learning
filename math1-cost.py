import matplotlib.pyplot as plt
import matplotlib

# ==================== 中文支持 ====================
# 设置中文字体，避免乱码（如果系统有安装更合适的字体可替换，如 'Microsoft YaHei'）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ==================== 成本数据 ====================
# 各成本项的名称和金额（单位：元）
cost_items = [
    ("行驶能源成本\n(燃油+电耗)",25765.8564 ),
    ("碳排放成本", 5559.1958),
    ("车辆启动成本\n(400元/辆)", 20800),
    ("时间窗惩罚成本\n(早到+晚到)", 508.4819+16763.4201),  # 合并早到晚到
]

# 提取标签和数值
labels = [item[0] for item in cost_items]
values = [item[1] for item in cost_items]
total_cost =69396.9542  # 总成本
# 可选：检查总和是否匹配
sum_values = sum(values)
print(f"成本总和: {sum_values:.4f}，总成本: {total_cost:.4f}")

# ==================== 环形图绘制 ====================
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(aspect="equal"))

# 自定义颜色（柔和且区分的色调）
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F9CA24']
# 可选爆炸效果，突出某个扇区
explode = (0.02, 0.02, 0.02, 0.02)

# 绘制环形图
wedges, texts, autotexts = ax.pie(
    values,
    labels=None,                     # 手动设置标签避免重叠
    autopct='%1.1f%%',              # 显示百分比
    startangle=90,                  # 起始角度（从顶部开始）
    colors=colors,
    explode=explode,
    wedgeprops=dict(width=0.4, edgecolor='w', linewidth=2),  # 环形宽度
    pctdistance=0.8,                # 百分比文本距圆心距离
)

# 设置百分比文本样式
for autotext in autotexts:
    autotext.set_fontsize(12)
    autotext.set_weight('bold')

# 在环形中心添加总成本数值
centre_circle = plt.Circle((0, 0), 0.25, fc='white', edgecolor='gray', linewidth=1.5)
ax.add_artist(centre_circle)
ax.text(0, 0, f'总成本\n{total_cost:,.1f} 元', ha='center', va='center', fontsize=16, weight='bold')

# 添加图例（放在右侧，内容包含成本项名称和金额）
legend_labels = [f"{item[0].replace(chr(10), ' ')}: {item[1]:,.1f}元" for item in cost_items]
ax.legend(wedges, legend_labels,
          title="成本构成",
          loc="center left",
          bbox_to_anchor=(1, 0, 0.5, 1),
          fontsize=11)

# 标题
ax.set_title("问题二成本构成图", fontsize=18, weight='bold', pad=20)

# 调整布局，为右侧图例留空间
plt.subplots_adjust(left=0.1, right=0.75)

# 保存图片（可选）
# plt.savefig("成本环形图.png", dpi=300, bbox_inches='tight')

plt.show()