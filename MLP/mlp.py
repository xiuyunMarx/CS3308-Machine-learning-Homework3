import os
import sys
from typing import List, Tuple, Optional
import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import MaxAbsScaler

def run_mlp_experiments(sample_size: Optional[int] = None, 
                        hidden_layers: Optional[Tuple[int]] = None, 
                        learning_rate: Optional[float] = None,
                        dim: Optional[int] = None):
    
    dataset_path = 'w1a'
    

    print(f"Loading dataset: {dataset_path}...")
    
    # 使用 sklearn 加载 libsvm 格式的数据
    # X 是稀疏矩阵，y 是标签
    X, y = load_svmlight_file(dataset_path)
    
    # 1. 调整样本数量 (Sample Size)
    if sample_size is not None and sample_size < X.shape[0]:
        X = X[:sample_size]
        y = y[:sample_size]
        print(f"Using a sample size of {sample_size}.")

    # 2. 调整特征维度 (Dimensionality)
    if dim is not None:
        if dim < X.shape[1]:
            print(f"Reducing feature dimensions to {dim}.")
            X = X[:, :dim]
        else:
            print(f"Requested dim {dim} is larger than actual dim {X.shape[1]}, keeping original.")

    # 数据缩放 (MLP 对数据缩放非常敏感，稀疏数据通常使用 MaxAbsScaler)
    scaler = MaxAbsScaler()
    X = scaler.fit_transform(X)

    # 3. 设置参数
    # 默认参数
    h_layers = hidden_layers if hidden_layers is not None else (100,)
    lr = learning_rate if learning_rate is not None else 0.001
    
    print(f"Configuration: Hidden Layers={h_layers}, Learning Rate={lr}")

    # 初始化 MLP 分类器
    # solver='adam' 在相对较大的数据集上效果较好
    # max_iter 限制迭代次数以防止运行时间过长
    mlp = MLPClassifier(hidden_layer_sizes=h_layers, 
                        learning_rate_init=lr,
                        activation='relu',
                        solver='adam',
                        alpha=0.0001, # L2 正则化
                        max_iter=200,
                        random_state=42)

    # 4. 执行 5-折交叉验证 (5-fold Cross Validation)
    print("Running 5-fold Cross Validation...")
    # n_jobs=-1 使用所有 CPU 核心加速
    scores = cross_val_score(mlp, X, y, cv=5, n_jobs=-1)
    
    mean_acc = scores.mean() * 100 # 转换为百分比
    print(f"Average Accuracy: {mean_acc:.2f}%")
    
    return mean_acc

if __name__ == "__main__":
    # 存储结果
    results: List[dict] = []
    
    print("=== Running MLP Custom Experiments ===")
    
    # 定义要遍历的参数空间
    # 1. 样本大小
    sample_sizes = [500, 1000, 2000]
    # 2. 特征维度
    dims = [50, 100, 200]
    # 3. 隐藏层结构 (例如: (50,) 表示一层50个神经元, (50, 20) 表示两层)
    layer_configs = [(50,), (100,), (100, 50)]
    # 4. 学习率
    lrs = [0.001, 0.01]

    for sample_size in sample_sizes:
        for dim in dims:
            for layers in layer_configs:
                for lr in lrs:
                    print("-" * 30)
                    acc = run_mlp_experiments(sample_size=sample_size, 
                                              dim=dim, 
                                              hidden_layers=layers, 
                                              learning_rate=lr)
                    
                    results.append({
                        'sample_size': sample_size,
                        'dim': dim,
                        'layers': layers,
                        'lr': lr,
                        'accuracy': acc
                    })

    print("\n=== Summary of MLP Experiments ===")
    print(f"{'Size':<10} {'Dim':<10} {'Layers':<15} {'LR':<10} {'Accuracy':<10}")
    for res in results:
        print(f"{res['sample_size']:<10} {res['dim']:<10} {str(res['layers']):<15} {res['lr']:<10} {res['accuracy']:.2f}%")