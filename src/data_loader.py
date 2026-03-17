"""
数据加载模块
支持从多种来源加载信用评分数据集
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml


def load_german_credit():
    """
    加载 German Credit Data 数据集

    来源：UCI Machine Learning Repository
    目标变量：Creditability（good/bad）
    特征数：20个（7个数值型，13个类别型）

    Returns:
        X: 特征 DataFrame
        y: 目标变量（0=bad, 1=good）
        feature_names: 特征名称列表
        sensitive_attributes: 敏感属性列表
    """
    # 从 OpenML 获取数据
    data = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
    df = data.frame

    # 转换目标变量：good=1, bad=0
    y = (df['class'] == 'good').astype(int)

    # 移除目标变量
    X = df.drop('class', axis=1)

    # 特征名称
    feature_names = list(X.columns)

    # 定义敏感属性（基于课题需求）
    # 根据数据集中的实际列名选择
    sensitive_attributes = ['personal_status', 'other_parties', 'property_magnitude']

    return X, y, feature_names, sensitive_attributes


def load_adult_income():
    """
    加载 Adult Income 数据集（备用数据集）

    来源：UCI Machine Learning Repository
    目标变量：income（>50K, <=50K）

    Returns:
        X, y, feature_names, sensitive_attributes
    """
    data = fetch_openml(name='adult', version=2, as_frame=True, parser='auto')
    df = data.frame

    # 转换目标变量
    y = (df['class'] == '>50K').astype(int)
    X = df.drop('class', axis=1)

    feature_names = list(X.columns)

    # 敏感属性
    sensitive_attributes = ['sex', 'race', 'native-country']

    return X, y, feature_names, sensitive_attributes


def load_data(dataset_name='german'):
    """
    主加载函数

    Args:
        dataset_name: 'german' 或 'adult'

    Returns:
        数据集字典
    """
    if dataset_name == 'german':
        X, y, features, sensitive = load_german_credit()
        dataset_info = {
            'name': 'German Credit Data',
            'description': '信贷审批数据集，包含20个特征',
            'samples': len(y),
            'positive_rate': y.mean(),
        }
    else:
        X, y, features, sensitive = load_adult_income()
        dataset_info = {
            'name': 'Adult Income Data',
            'description': '收入预测数据集，可用于模拟信贷场景',
            'samples': len(y),
            'positive_rate': y.mean(),
        }

    return {
        'X': X,
        'y': y,
        'feature_names': features,
        'sensitive_attributes': sensitive,
        'info': dataset_info,
    }


if __name__ == '__main__':
    # 测试数据加载
    data = load_data('german')
    print(f"数据集: {data['info']['name']}")
    print(f"样本数: {data['info']['samples']}")
    print(f"正样本率: {data['info']['positive_rate']:.2%}")
    print(f"敏感属性: {data['sensitive_attributes']}")
    print(f"\n特征列表:")
    for i, feat in enumerate(data['feature_names'][:10], 1):
        print(f"  {i}. {feat}")
