#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征与敏感属性相关性分析
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif

from src.data_loader import load_data

# Use default matplotlib settings (English only)
plt.rcParams.update(plt.rcParamsDefault)

def analyze_correlation():
    """
    分析特征与敏感属性的相关性
    """
    print("=== 特征与敏感属性相关性分析 ===")
    
    # 加载数据
    data = load_data('german')
    X = data['X']
    y = data['y']
    feature_names = data['feature_names']
    sensitive_attributes = data['sensitive_attributes']
    
    print(f"数据集: {data['info']['name']}")
    print(f"样本数: {data['info']['samples']}")
    print(f"特征数: {len(feature_names)}")
    print(f"敏感属性: {sensitive_attributes}")
    
    # 选择主要敏感属性
    main_sensitive_attr = 'personal_status'
    print(f"\n分析主要敏感属性: {main_sensitive_attr}")
    
    # 分析敏感属性分布
    print("\n敏感属性分布:")
    print(X[main_sensitive_attr].value_counts())
    
    # 分析各敏感属性类别的正预测率（基于真实标签）
    print("\n各敏感属性类别的正样本率:")
    for attr_value in X[main_sensitive_attr].unique():
        mask = X[main_sensitive_attr] == attr_value
        positive_rate = y[mask].mean()
        count = mask.sum()
        print(f"{attr_value}: {positive_rate:.4f} ({count} 样本)")
    
    # 编码类别特征
    X_encoded = X.copy()
    label_encoders = {}
    
    for col in X.columns:
        if X[col].dtype == 'object' or isinstance(X[col].dtype, pd.CategoricalDtype):
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col])
            label_encoders[col] = le
    
    # 计算特征与敏感属性的相关性
    print("\n特征与敏感属性的相关性:")
    correlation_matrix = X_encoded.corr()
    sensitive_correlation = correlation_matrix[main_sensitive_attr].abs().sort_values(ascending=False)
    
    print("\n与敏感属性相关性最高的特征:")
    for feat, corr in sensitive_correlation.items():
        if feat != main_sensitive_attr:
            print(f"{feat}: {corr:.4f}")
    
    # 计算互信息
    print("\n特征与敏感属性的互信息:")
    mi = mutual_info_classif(X_encoded.drop(main_sensitive_attr, axis=1), 
                            X_encoded[main_sensitive_attr], 
                            random_state=42)
    mi_df = pd.DataFrame({'feature': X_encoded.columns.drop(main_sensitive_attr), 
                         'mutual_info': mi})
    mi_df = mi_df.sort_values('mutual_info', ascending=False)
    
    print("\n与敏感属性互信息最高的特征:")
    for _, row in mi_df.iterrows():
        print(f"{row['feature']}: {row['mutual_info']:.4f}")
    
    # 可视化相关性
    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation_matrix, cmap='coolwarm', annot=False, fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('charts/correlation_heatmap.png', dpi=150)
    print("\n相关性热力图已保存到: charts/correlation_heatmap.png")
    
    # 分析特征与目标变量的相关性
    print("\n特征与目标变量的相关性:")
    target_correlation = X_encoded.corrwith(y).abs().sort_values(ascending=False)
    
    print("\n与目标变量相关性最高的特征:")
    for feat, corr in target_correlation.items():
        print(f"{feat}: {corr:.4f}")
    
    # 识别需要注意的特征
    high_corr_threshold = 0.1
    high_corr_features = sensitive_correlation[sensitive_correlation > high_corr_threshold].index.tolist()
    high_corr_features.remove(main_sensitive_attr)
    
    print(f"\n与敏感属性相关性高于 {high_corr_threshold} 的特征:")
    print(high_corr_features)
    
    return {
        'correlation_matrix': correlation_matrix,
        'sensitive_correlation': sensitive_correlation,
        'target_correlation': target_correlation,
        'high_corr_features': high_corr_features,
        'X_encoded': X_encoded
    }

if __name__ == '__main__':
    import os
    if not os.path.exists('charts'):
        os.makedirs('charts')
    
    results = analyze_correlation()
