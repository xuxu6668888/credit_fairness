"""
模型训练模块
包含基准模型（LR, RF）和改进模型
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib


def train_logistic_regression(X_train, y_train, random_state=42):
    """
    训练逻辑回归模型

    Args:
        X_train, y_train: 训练数据
        random_state: 随机种子

    Returns:
        训练好的模型
    """
    model = LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        solver='lbfgs'
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, random_state=42, n_estimators=100):
    """
    训练随机森林模型

    Args:
        X_train, y_train: 训练数据
        random_state: 随机种子
        n_estimators: 树的数量

    Returns:
        训练好的模型
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train, random_state=42):
    """
    训练梯度提升模型（可选，更强的基准）

    Returns:
        训练好的模型
    """
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, model_name='Model'):
    """
    评估模型性能

    Args:
        model: 训练好的模型
        X_test, y_test: 测试数据
        model_name: 模型名称

    Returns:
        评估指标字典
    """
    # 预测
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 计算指标
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
    }

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"{model_name} 评估结果")
    print(f"{'='*50}")
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"F1分数 (F1-Score):  {metrics['f1']:.4f}")
    print(f"AUC:                {metrics['auc']:.4f}")
    print(f"\n混淆矩阵:")
    print(cm)

    return metrics, cm, y_pred, y_proba


def get_feature_importance(model, feature_names, model_type='lr'):
    """
    获取特征重要性

    Args:
        model: 训练好的模型
        feature_names: 特征名称列表
        model_type: 'lr' 或 'rf'

    Returns:
        特征重要性 DataFrame
    """
    if model_type == 'lr':
        # LR 使用系数绝对值
        importance = np.abs(model.coef_[0])
    else:
        # RF 使用特征重要性
        importance = model.feature_importances_

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)

    return importance_df


def train_all_baselines(X_train, y_train):
    """
    训练所有基准模型

    Returns:
        包含所有模型的字典
    """
    print("训练基准模型...")

    models = {
        'LogisticRegression': train_logistic_regression(X_train, y_train),
        'RandomForest': train_random_forest(X_train, y_train),
        'GradientBoosting': train_gradient_boosting(X_train, y_train),
    }

    print("模型训练完成！")
    return models


if __name__ == '__main__':
    # 简单测试
    from data_loader import load_data
    from preprocessing import preprocess_data

    data = load_data('german')
    processed = preprocess_data(data['X'], data['y'])

    models = train_all_baselines(processed['X_train'], processed['y_train'])

    for name, model in models.items():
        evaluate_model(model, processed['X_test'], processed['y_test'], name)
