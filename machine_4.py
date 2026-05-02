import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 数据集 ====================
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([4.5, 4.75, 4.91, 5.34, 5.8, 7.05, 7.9, 8.23, 8.7, 9.5])

# ==================== 树节点类 ====================
class TreeNode:
    def __init__(self, depth=0):
        self.depth = depth
        self.threshold = None    # 切分阈值
        self.left = None         # 左子树 (x <= threshold)
        self.right = None        # 右子树 (x > threshold)
        self.value = None        # 叶节点的预测值
        self.is_leaf = False
        self.samples_idx = None  # 样本索引
        self.mse = None          # 均方误差

# ==================== 最小二乘回归树 ====================
class LeastSquaresRegressionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.root = None
    
    def fit(self, X, y):
        indices = np.arange(len(X))
        self.root = self._build_tree(X, y, indices, depth=0)
    
    def _calculate_mse(self, y):
        """计算均方误差"""
        if len(y) == 0:
            return 0
        mean = np.mean(y)
        return np.sum((y - mean) ** 2)
    
    def _find_best_split(self, X, y, indices):
        """寻找最优切分点"""
        current_X = X[indices]
        current_y = y[indices]
        
        best_threshold = None
        best_mse = float('inf')
        best_left_idx = None
        best_right_idx = None
        
        # 排序后遍历所有可能的切分点
        sorted_idx = np.argsort(current_X)
        for i in range(len(sorted_idx) - 1):
            # 切分点取相邻两值的中点
            threshold = (current_X[sorted_idx[i]] + current_X[sorted_idx[i+1]]) / 2
            
            left_mask = current_X <= threshold
            right_mask = ~left_mask
            
            left_y = current_y[left_mask]
            right_y = current_y[right_mask]
            
            if len(left_y) == 0 or len(right_y) == 0:
                continue
            
            # 计算切分后的总MSE
            mse = self._calculate_mse(left_y) + self._calculate_mse(right_y)
            
            if mse < best_mse:
                best_mse = mse
                best_threshold = threshold
                best_left_idx = indices[left_mask]
                best_right_idx = indices[right_mask]
        
        return best_threshold, best_mse, best_left_idx, best_right_idx
    
    def _build_tree(self, X, y, indices, depth):
        """递归构建树"""
        node = TreeNode(depth=depth)
        node.samples_idx = indices
        current_y = y[indices]
        node.mse = self._calculate_mse(current_y)
        
        # 终止条件：达到最大深度、样本数<=1、MSE为0
        if depth >= self.max_depth or len(indices) <= 1 or node.mse < 1e-10:
            node.is_leaf = True
            node.value = np.mean(current_y)
            return node
        
        # 寻找最优切分
        threshold, mse, left_idx, right_idx = self._find_best_split(X, y, indices)
        
        if threshold is None:
            node.is_leaf = True
            node.value = np.mean(current_y)
            return node
        
        node.threshold = threshold
        node.left = self._build_tree(X, y, left_idx, depth + 1)
        node.right = self._build_tree(X, y, right_idx, depth + 1)
        
        return node
    
    def predict(self, X):
        return np.array([self._predict_single(x, self.root) for x in X])
    
    def _predict_single(self, x, node):
        if node.is_leaf:
            return node.value
        if x <= node.threshold:
            return self._predict_single(x, node.left)
        else:
            return self._predict_single(x, node.right)

# ==================== 可视化：树结构 ====================
def draw_tree_structure(node, ax, x_center, y_center, x_half, y_gap=1.5):
    """绘制决策树结构"""
    if node is None:
        return
    
    # 节点样式
    if node.is_leaf:
        text = f"ŷ = {node.value:.2f}"
        color = '#90EE90'
        width, height = 1.2, 0.6
    else:
        text = f"x ≤ {node.threshold:.1f}"
        color = '#87CEEB'
        width, height = 1.4, 0.6
    
    # 绘制节点框
    bbox = FancyBboxPatch(
        (x_center - width/2, y_center - height/2), 
        width, height,
        boxstyle="round,pad=0.1",
        facecolor=color, 
        edgecolor='black',
        linewidth=1.5
    )
    ax.add_patch(bbox)
    ax.text(x_center, y_center, text, ha='center', va='center', 
            fontsize=9, fontweight='bold')
    
    # 绘制子节点
    if not node.is_leaf:
        child_y = y_center - y_gap
        
        # 左子树 (是)
        left_x = x_center - x_half
        ax.annotate('', 
                    xy=(left_x, child_y + 0.3), 
                    xytext=(x_center - width/2, y_center - height/2),
                    arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
        mid_x_left = (x_center + left_x) / 2 - 0.3
        mid_y_left = (y_center + child_y) / 2
        ax.text(mid_x_left, mid_y_left, '是', fontsize=8, color='green', fontweight='bold')
        draw_tree_structure(node.left, ax, left_x, child_y, x_half/2, y_gap)
        
        # 右子树 (否)
        right_x = x_center + x_half
        ax.annotate('', 
                    xy=(right_x, child_y + 0.3), 
                    xytext=(x_center + width/2, y_center - height/2),
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
        mid_x_right = (x_center + right_x) / 2 + 0.3
        mid_y_right = (y_center + child_y) / 2
        ax.text(mid_x_right, mid_y_right, '否', fontsize=8, color='red', fontweight='bold')
        draw_tree_structure(node.right, ax, right_x, child_y, x_half/2, y_gap)

# ==================== 打印树结构 ====================
def print_tree(node, prefix="", is_left=True):
    """打印树的文本结构"""
    if node is None:
        return
    
    connector = "├── " if is_left else "└── "
    
    if node.is_leaf:
        print(f"{prefix}{connector}[叶节点] 预测值 = {node.value:.2f}, "
              f"样本数 = {len(node.samples_idx)}, MSE = {node.mse:.2f}")
    else:
        print(f"{prefix}{connector}[节点] x ≤ {node.threshold:.1f}, "
              f"样本数 = {len(node.samples_idx)}, MSE = {node.mse:.2f}")
        
        if node.left:
            print_tree(node.left, prefix + "│   ", True)
        if node.right:
            print_tree(node.right, prefix + "    ", False)

# ==================== 主程序 ====================
# 训练模型
tree = LeastSquaresRegressionTree(max_depth=3)
tree.fit(X, y)

# 打印树结构
print("=" * 60)
print("最小二乘回归树结构 (深度=3)")
print("=" * 60)
print_tree(tree.root)

# ==================== 绘图 ====================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 左图：决策树结构
ax1 = axes[0]
ax1.set_xlim(-7, 7)
ax1.set_ylim(-7, 2)
ax1.set_aspect('equal')
ax1.axis('off')
ax1.set_title('最小二乘回归树结构 (深度=3)', fontsize=14, fontweight='bold', pad=20)

# 图例
legend_elements = [
    mpatches.Patch(facecolor='#87CEEB', edgecolor='black', label='内部节点 (切分条件)'),
    mpatches.Patch(facecolor='#90EE90', edgecolor='black', label='叶节点 (预测值)')
]
ax1.legend(handles=legend_elements, loc='lower right', fontsize=10)

draw_tree_structure(tree.root, ax1, 0, 0, 3.5, y_gap=1.8)

# 右图：回归拟合结果
ax2 = axes[1]
ax2.scatter(X, y, color='blue', s=100, zorder=5, label='原始数据点', edgecolors='black')

# 生成预测曲线
X_plot = np.linspace(0, 11, 200)
y_plot = tree.predict(X_plot)
ax2.step(X_plot, y_plot, where='post', color='red', linewidth=2, label='回归树预测')

# 标注预测值
for i in range(len(X)):
    y_pred = tree.predict(np.array([X[i]]))[0]
    ax2.annotate(f'({X[i]}, {y[i]:.2f})', 
                 xy=(X[i], y[i]), 
                 xytext=(0, 15), 
                 textcoords='offset points',
                 fontsize=7, ha='center')

ax2.set_xlabel('X', fontsize=12)
ax2.set_ylabel('Y', fontsize=12)
ax2.set_title('最小二乘回归树拟合结果', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10, loc='upper left')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 11)
ax2.set_ylim(3, 11)

plt.tight_layout()
plt.savefig('least_squares_regression_tree.png', dpi=150, bbox_inches='tight')
plt.show()

# ==================== 测试预测 ====================
print("\n" + "=" * 60)
print("预测结果验证")
print("=" * 60)
test_X = np.array([1.5, 3.5, 6.5, 9.5])
predictions = tree.predict(test_X)
for x, y_pred in zip(test_X, predictions):
    print(f"x = {x:.1f} → 预测值 y = {y_pred:.2f}")