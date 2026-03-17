"""
数据预处理模块
处理缺失值、编码类别变量、特征缩放
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def preprocess_data(X, y, test_size=0.2, random_state=42):
    """
    完整的数据预处理流程

    Args:
        X: 特征 DataFrame
        y: 目标变量 Series
        test_size: 测试集比例
        random_state: 随机种子

    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    # 分离数值型和类别型特征
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"数值型特征 ({len(numerical_cols)}): {numerical_cols}")
    print(f"类别型特征 ({len(categorical_cols)}): {categorical_cols}")

    # 创建预处理器
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
        ],
        remainder='passthrough'
    )

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 拟合并转换
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 获取处理后的特征名称
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols).tolist()
    all_feature_names = numerical_cols + cat_feature_names

    return {
        'X_train': X_train_processed,
        'X_test': X_test_processed,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'feature_names': all_feature_names,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
    }


def get_sensitive_attribute_mapping(X, sensitive_attrs):
    """
    获取敏感属性的编码映射（用于后续分析）

    Args:
        X: 原始特征 DataFrame
        sensitive_attrs: 敏感属性名称列表

    Returns:
        映射字典 {属性名: {原始值: 编码值}}
    """
    mapping = {}
    for attr in sensitive_attrs:
        if attr in X.columns:
            le = LabelEncoder()
            encoded = le.fit_transform(X[attr])
            mapping[attr] = dict(zip(le.classes_, range(len(le.classes_))))
    return mapping


if __name__ == '__main__':
    # 测试预处理流程
    from data_loader import load_data

    data = load_data('german')
    processed = preprocess_data(data['X'], data['y'])

    print(f"\n训练集形状: {processed['X_train'].shape}")
    print(f"测试集形状: {processed['X_test'].shape}")
    print(f"特征数量: {len(processed['feature_names'])}")
