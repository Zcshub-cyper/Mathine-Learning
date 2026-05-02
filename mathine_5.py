import math
from collections import Counter

# ============================================================
# 数据准备
# ============================================================
data = [
    {"ID": 1,  "年龄": "青年", "有工作": "否", "有自己的房子": "否", "信贷情况": "一般", "类别": "否"},
    {"ID": 2,  "年龄": "青年", "有工作": "否", "有自己的房子": "否", "信贷情况": "好",   "类别": "否"},
    {"ID": 3,  "年龄": "青年", "有工作": "是", "有自己的房子": "否", "信贷情况": "好",   "类别": "是"},
    {"ID": 4,  "年龄": "青年", "有工作": "是", "有自己的房子": "是", "信贷情况": "好",   "类别": "是"},
    {"ID": 5,  "年龄": "青年", "有工作": "是", "有自己的房子": "是", "信贷情况": "非常好","类别": "是"},
    {"ID": 6,  "年龄": "青年", "有工作": "是", "有自己的房子": "是", "信贷情况": "一般", "类别": "是"},
    {"ID": 7,  "年龄": "青年", "有工作": "否", "有自己的房子": "否", "信贷情况": "一般", "类别": "否"},
    {"ID": 8,  "年龄": "中年", "有工作": "否", "有自己的房子": "否", "信贷情况": "一般", "类别": "否"},
    {"ID": 9,  "年龄": "中年", "有工作": "否", "有自己的房子": "否", "信贷情况": "好",   "类别": "否"},
    {"ID": 10, "年龄": "中年", "有工作": "是", "有自己的房子": "是", "信贷情况": "好",   "类别": "是"},
    {"ID": 11, "年龄": "中年", "有工作": "否", "有自己的房子": "是", "信贷情况": "非常好","类别": "是"},
    {"ID": 12, "年龄": "中年", "有工作": "否", "有自己的房子": "是", "信贷情况": "非常好","类别": "是"},
    {"ID": 13, "年龄": "中年", "有工作": "是", "有自己的房子": "是", "信贷情况": "好",   "类别": "是"},
    {"ID": 14, "年龄": "老年", "有工作": "否", "有自己的房子": "是", "信贷情况": "非常好","类别": "是"},
    {"ID": 15, "年龄": "老年", "有工作": "否", "有自己的房子": "是", "信贷情况": "好",   "类别": "是"},
    {"ID": 16, "年龄": "老年", "有工作": "是", "有自己的房子": "否", "信贷情况": "好",   "类别": "是"},
    {"ID": 17, "年龄": "老年", "有工作": "是", "有自己的房子": "否", "信贷情况": "非常好","类别": "是"},
]

features = ["年龄", "有工作", "有自己的房子", "信贷情况"]
target = "类别"


# ============================================================
# 辅助函数
# ============================================================
def entropy(samples):
    """计算熵 H(D) = -Σ p_k * log2(p_k)"""
    n = len(samples)
    counts = Counter(s[target] for s in samples)
    ent = 0.0
    print(f"    样本数={n}, 类别分布: {dict(counts)}")
    for label, cnt in counts.items():
        pk = cnt / n
        if pk > 0:
            ent -= pk * math.log2(pk)
            print(f"    p({label}) = {cnt}/{n} = {pk:.4f},  -p*log2(p) = {pk * math.log2(pk):.4f}")
    print(f"    H(D) = {ent:.4f}")
    return ent


def conditional_entropy(samples, feat):
    """计算条件熵 H(D|A) = Σ (|Dv|/|D|) * H(Dv)"""
    n = len(samples)
    groups = {}
    for s in samples:
        groups.setdefault(s[feat], []).append(s)
    cond_ent = 0.0
    for val in sorted(groups.keys()):
        subset = groups[val]
        ratio = len(subset) / n
        print(f"\n    ---- {feat}={val} (样本数={len(subset)}, 占比={ratio:.4f}) ----")
        h = entropy(subset)
        cond_ent += ratio * h
    print(f"\n    条件熵 H(D|{feat}) = {cond_ent:.4f}")
    return cond_ent


def gini(samples):
    """计算基尼指数 Gini(D) = 1 - Σ p_k^2"""
    n = len(samples)
    counts = Counter(s[target] for s in samples)
    g = 1.0
    print(f"    样本数={n}, 类别分布: {dict(counts)}")
    for label, cnt in counts.items():
        pk = cnt / n
        g -= pk ** 2
        print(f"    p({label})^2 = ({cnt}/{n})^2 = {pk ** 2:.4f}")
    print(f"    Gini(D) = {g:.4f}")
    return g


def gini_index_for_feature(samples, feat):
    """计算特征A的基尼指数 Gini(D,A) = Σ (|Dv|/|D|)*Gini(Dv)"""
    n = len(samples)
    groups = {}
    for s in samples:
        groups.setdefault(s[feat], []).append(s)
    gi = 0.0
    for val in sorted(groups.keys()):
        subset = groups[val]
        ratio = len(subset) / n
        print(f"\n    ---- {feat}={val} (样本数={len(subset)}, 占比={ratio:.4f}) ----")
        g = gini(subset)
        gi += ratio * g
    print(f"\n    Gini_index(D,{feat}) = {gi:.4f}")
    return gi


def gini_index_binary(samples, feat, val):
    """CART二分法：计算将特征feat按值val分为{=val}和{!=val}两组的基尼指数"""
    n = len(samples)
    left = [s for s in samples if s[feat] == val]
    right = [s for s in samples if s[feat] != val]

    print(f"\n    二分: {feat}={val} vs {feat}≠{val}")
    print(f"    ---- {feat}={val} (样本数={len(left)}) ----")
    g_left = gini(left)
    print(f"    ---- {feat}≠{val} (样本数={len(right)}) ----")
    g_right = gini(right)

    gi = len(left) / n * g_left + len(right) / n * g_right
    print(f"    Gini_index(D,{feat}={val}) = {len(left)}/{n}*{g_left:.4f} + {len(right)}/{n}*{g_right:.4f} = {gi:.4f}")
    return gi, val


def same_class(samples):
    """判断样本是否属于同一类"""
    labels = set(s[target] for s in samples)
    return len(labels) == 1


def majority(samples):
    """返回多数类"""
    counts = Counter(s[target] for s in samples)
    return counts.most_common(1)[0][0]


# ============================================================
# ID3 算法（递归建树）
# ============================================================
def id3_build(samples, used_features, depth=0):
    indent = "  " * depth
    print(f"\n{'='*60}")
    print(f"{indent}[ID3] 当前节点, 深度={depth}, 样本数={len(samples)}")

    # 终止条件1: 所有样本同类
    if same_class(samples):
        label = samples[0][target]
        print(f"{indent}  => 所有样本同属类别 '{label}', 叶节点")
        return {"label": label, "leaf": True}

    # 终止条件2: 无可用特征
    remaining = [f for f in features if f not in used_features]
    if not remaining:
        label = majority(samples)
        print(f"{indent}  => 无剩余特征, 叶节点(多数类='{label}')")
        return {"label": label, "leaf": True}

    # 计算当前数据集的熵
    print(f"\n{indent}  计算当前数据集的熵:")
    h_d = entropy(samples)

    # 计算每个特征的信息增益
    print(f"\n{indent}  计算各特征的信息增益:")
    best_gain = -1
    best_feat = None
    best_cond_ent = None

    for feat in remaining:
        print(f"\n{indent}  --- 特征: {feat} ---")
        ce = conditional_entropy(samples, feat)
        gain = h_d - ce
        print(f"  信息增益 Gain(D,{feat}) = H(D) - H(D|{feat}) = {h_d:.4f} - {ce:.4f} = {gain:.4f}")
        if gain > best_gain:
            best_gain = gain
            best_feat = feat
            best_cond_ent = ce

    print(f"\n{indent}  ** 最佳划分特征: {best_feat}, 信息增益 = {best_gain:.4f} **")

    # 按最佳特征划分
    groups = {}
    for s in samples:
        groups.setdefault(s[best_feat], []).append(s)

    new_used = used_features | {best_feat}
    tree = {"feature": best_feat, "children": {}}

    for val in sorted(groups.keys()):
        print(f"\n{indent}  生成子节点: {best_feat}={val}")
        tree["children"][val] = id3_build(groups[val], new_used, depth + 1)

    return tree


# ============================================================
# CART 算法（递归建树，二分法）
# ============================================================
def cart_build(samples, depth=0):
    indent = "  " * depth
    print(f"\n{'='*60}")
    print(f"{indent}[CART] 当前节点, 深度={depth}, 样本数={len(samples)}")

    # 终止条件1: 所有样本同类
    if same_class(samples):
        label = samples[0][target]
        print(f"{indent}  => 所有样本同属类别 '{label}', 叶节点")
        return {"label": label, "leaf": True}

    # 终止条件2: 特征无法进一步划分
    if not samples:
        return {"label": "未知", "leaf": True}

    # 计算当前基尼指数
    print(f"\n{indent}  计算当前数据集的基尼指数:")
    gini_d = gini(samples)

    # 对每个特征的每个取值做二分，找最佳划分
    print(f"\n{indent}  计算各特征各取值的基尼指数(二分法):")
    best_gi = float('inf')
    best_feat = None
    best_val = None

    for feat in features:
        values = sorted(set(s[feat] for s in samples))
        # 只需要对每个值做一次二分（分成 "等于该值" vs "不等于该值"）
        for val in values:
            print(f"\n{indent}  --- 特征: {feat}, 划分点: {feat}={val} ---")
            gi, _ = gini_index_binary(samples, feat, val)
            if gi < best_gi:
                best_gi = gi
                best_feat = feat
                best_val = val

    print(f"\n{indent}  ** 最佳划分: {best_feat}={best_val}, 基尼指数 = {best_gi:.4f} **")

    # 二分划分
    left = [s for s in samples if s[best_feat] == best_val]
    right = [s for s in samples if s[best_feat] != best_val]

    tree = {"feature": best_feat, "value": best_val, "children": {}}

    print(f"\n{indent}  生成左子节点: {best_feat}={best_val} (样本数={len(left)})")
    tree["children"]["是"] = cart_build(left, depth + 1)

    print(f"\n{indent}  生成右子节点: {best_feat}≠{best_val} (样本数={len(right)})")
    tree["children"]["否"] = cart_build(right, depth + 1)

    return tree


# ============================================================
# 打印树结构
# ============================================================
def print_tree(tree, prefix="", is_last=True, connector=""):
    """美观地打印决策树"""
    if tree.get("leaf"):
        print(f"{prefix}{connector}[叶节点] 类别={tree['label']}")
    else:
        if "value" in tree:  # CART
            node_text = f"{tree['feature']}={tree['value']}?"
        else:  # ID3
            node_text = f"{tree['feature']}"
        print(f"{prefix}{connector}{node_text}")

        if "value" in tree:  # CART binary
            child_prefix = prefix + ("    " if is_last else "│   ")
            print_tree(tree["children"]["是"], child_prefix, False, "├── 是: ")
            print_tree(tree["children"]["否"], child_prefix, True,  "└── 否: ")
        else:  # ID3 multi-way
            keys = sorted(tree["children"].keys())
            for i, val in enumerate(keys):
                is_last_child = (i == len(keys) - 1)
                child_prefix = prefix + ("    " if is_last else "│   ")
                connector_str = "└── " if is_last_child else "├── "
                sub_is_last = True
                if not tree["children"][val].get("leaf"):
                    print(f"{child_prefix}{connector_str}{val}:")
                    print_tree(tree["children"][val], child_prefix + ("    " if is_last_child else "│   "), True, "")
                else:
                    print_tree(tree["children"][val], child_prefix, is_last_child, f"{connector_str}{val}: ")


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  ID3 算法生成决策树（基于信息增益）")
    print("=" * 70)
    id3_tree = id3_build(data, set())

    print("\n\n")
    print("=" * 70)
    print("  ID3 决策树结构")
    print("=" * 70)
    print_tree(id3_tree)

    print("\n\n")
    print("=" * 70)
    print("  CART 算法生成决策树（基于基尼指数，二分法）")
    print("=" * 70)
    cart_tree = cart_build(data)

    print("\n\n")
    print("=" * 70)
    print("  CART 决策树结构")
    print("=" * 70)
    print_tree(cart_tree)
