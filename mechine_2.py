import torch
from sklearn.model_selection import KFold

# 设置随机种子
seed = 3407
torch.manual_seed(seed)

# 示例数据集 (假设有100个样本，每个样本有10个特征)
data = torch.randn(100, 10)  # 100个样本，每个样本有10个特征

# 创建 KFold 对象，n_splits=5 表示将数据集划分为 5 份
kf = KFold(n_splits=5, shuffle=True, random_state=seed)

# 遍历每个折
for fold, (train_index, test_index) in enumerate(kf.split(data)):
    train_data, test_data = data[train_index], data[test_index]
    print(f'Fold {fold + 1}')
    print(f'Train indices: {train_index}')
    print(f'Test indices: {test_index}')
    print(f'Train data: {train_data}')
    print(f'Test data: {test_data}')
    print('-' * 40)