"""
后处理公平性改进模块
实现简化的公平性约束方法
"""

import numpy as np
from sklearn.metrics import confusion_matrix


def _legacy_reject_option_classification(y_pred, y_proba, sensitive_attr,
                                  threshold_low=0.2, threshold_high=0.8,
                                  direction='favor_unprivileged',
                                  y_true=None,
                                  unprivileged_groups=None,
                                  privileged_groups=None,
                                  adjustment_strength=None):
    """
    拒绝选项分类 (Reject Option Classification)

    原理：对于预测概率在 [threshold_low, threshold_high] 区间的"边缘样本"，
    根据敏感属性调整预测结果

    Args:
        y_pred: 原始预测 (0/1)
        y_proba: 预测概率
        sensitive_attr: 敏感属性值
        threshold_low: 下阈值
        threshold_high: 上阈值
        direction: 调整方向
            - 'favor_unprivileged': 对弱势群体更有利
            - 'favor_privileged': 对优势群体更有利
        y_true: 真实标签（用于识别弱势群体）

    Returns:
        y_adjusted: 调整后的预测
        adjustment_info: 调整信息
    """
    y_adjusted = y_pred.copy()
    adjustment_info = {
        'total_adjusted': 0,
        'adjusted_from_0_to_1': 0,
        'adjusted_from_1_to_0': 0,
        'by_group': {},
        'privileged_groups': [],
        'unprivileged_groups': [],
        'group_accuracy': {}
    }

    # 识别边缘样本
    margin_mask = (y_proba > threshold_low) & (y_proba < threshold_high)
    print(f"\n边缘样本数: {margin_mask.sum()}, 总样本数: {len(y_pred)}")

    # 统计各群组的边缘样本
    groups = np.unique(sensitive_attr)
    for g in groups:
        adjustment_info['by_group'][g] = {
            'margin_samples': 0,
            'adjusted': 0,
            'positive_rate': 0.0,
            'count': 0,
            'accuracy': 0.0
        }

    # 基于数据分布识别弱势群体
    # 计算各群组的正预测率和准确率
    group_positive_rates = {}
    group_accuracies = {}
    
    for g in groups:
        mask = sensitive_attr == g
        group_positive_rates[g] = y_pred[mask].mean()
        if y_true is not None:
            group_accuracies[g] = np.mean(y_pred[mask] == y_true[mask])
        else:
            group_accuracies[g] = 0.5  # 默认值
        
        adjustment_info['by_group'][g]['positive_rate'] = group_positive_rates[g]
        adjustment_info['by_group'][g]['count'] = mask.sum()
        adjustment_info['by_group'][g]['accuracy'] = group_accuracies[g]
        adjustment_info['group_accuracy'][g] = group_accuracies[g]

    # 识别弱势群体（正预测率较低的群组）
    if direction == 'favor_unprivileged':
        # 按正预测率排序
        sorted_groups = sorted(groups, key=lambda x: group_positive_rates[x])
        # 识别弱势群体（正预测率最低的群组）
        # 使用更严格的标准：只选择正预测率最低的1-2个群组
        num_unprivileged = max(1, len(groups) // 2)
        unprivileged_groups = sorted_groups[:num_unprivileged]
        privileged_groups = sorted_groups[num_unprivileged:]
    else:
        # 按正预测率排序
        sorted_groups = sorted(groups, key=lambda x: group_positive_rates[x], reverse=True)
        # 识别优势群体（正预测率最高的群组）
        num_privileged = max(1, len(groups) // 2)
        privileged_groups = sorted_groups[:num_privileged]
        unprivileged_groups = sorted_groups[num_privileged:]

    adjustment_info['privileged_groups'] = privileged_groups
    adjustment_info['unprivileged_groups'] = unprivileged_groups

    print(f"\nROC方法调整信息:")
    print(f"弱势群体: {unprivileged_groups}")
    print(f"优势群体: {privileged_groups}")
    print(f"各群组正预测率:")
    for g in groups:
        print(f"  {g}: {group_positive_rates[g]:.4f} (准确率: {group_accuracies[g]:.4f})")

    # 计算调整阈值，基于各群组的正预测率差异
    positive_rates = list(group_positive_rates.values())
    rate_diff = max(positive_rates) - min(positive_rates) if len(positive_rates) > 1 else 0
    adjustment_strength = min(rate_diff * 2, 0.3)  # 调整强度与差异成正比

    print(f"\n调整参数:")
    print(f"正预测率差异: {rate_diff:.4f}")
    print(f"调整强度: {adjustment_strength:.3f}")

    # 根据敏感属性调整
    adjusted_count = 0
    for i in range(len(y_pred)):
        if margin_mask[i]:
            group = sensitive_attr[i]
            adjustment_info['by_group'][group]['margin_samples'] += 1

            if direction == 'favor_unprivileged':
                # 对弱势群体更有利的调整
                if group in unprivileged_groups:
                    # 对于弱势群体，更积极地调整为正预测
                    if y_pred[i] == 0:
                        # 根据调整强度动态调整阈值
                        if y_proba[i] > threshold_low - adjustment_strength:
                            y_adjusted[i] = 1
                            adjustment_info['adjusted_from_0_to_1'] += 1
                            adjustment_info['by_group'][group]['adjusted'] += 1
                            adjusted_count += 1
                    # 对于弱势群体，避免调整为负
                    elif y_pred[i] == 1:
                        # 不调整弱势群体的正预测
                        pass
                else:
                    # 对于优势群体，只在概率较低时调整为负
                    if y_pred[i] == 1:
                        # 更严格的阈值，避免过度调整
                        if y_proba[i] < threshold_high - adjustment_strength * 0.5:
                            y_adjusted[i] = 0
                            adjustment_info['adjusted_from_1_to_0'] += 1
                            adjustment_info['by_group'][group]['adjusted'] += 1
                            adjusted_count += 1
            else:
                # 对优势群体更有利的调整
                if group in privileged_groups:
                    # 如果优势群体预测为负，改为正
                    if y_pred[i] == 0:
                        if y_proba[i] > threshold_low - adjustment_strength:
                            y_adjusted[i] = 1
                            adjustment_info['adjusted_from_0_to_1'] += 1
                            adjustment_info['by_group'][group]['adjusted'] += 1
                            adjusted_count += 1

    adjustment_info['total_adjusted'] = adjusted_count

    print(f"\n调整结果:")
    print(f"总调整样本数: {adjustment_info['total_adjusted']}")
    print(f"从0到1: {adjustment_info['adjusted_from_0_to_1']}")
    print(f"从1到0: {adjustment_info['adjusted_from_1_to_0']}")
    print(f"各群组调整情况:")
    for g in groups:
        info = adjustment_info['by_group'][g]
        print(f"  {g}: 边缘样本 {info['margin_samples']}, 调整 {info['adjusted']}")

    return y_adjusted, adjustment_info


def _legacy_threshold_optimization(y_proba, y_true, sensitive_attr,
                           target_groups=None, objective='balanced'):
    """
    阈值优化方法

    为不同群组设置不同的预测阈值，以达到公平性目标

    Args:
        y_proba: 预测概率
        y_true: 真实标签
        sensitive_attr: 敏感属性值
        target_groups: 目标群组列表（如果为None，自动识别弱势群体）
        objective: 优化目标 ('balanced', 'dp', 'eo', 'dir')

    Returns:
        optimized_predictions: 优化后的预测
        thresholds: 各群组的最优阈值
        metrics: 优化后的公平性指标
    """
    from sklearn.metrics import confusion_matrix
    
    groups = np.unique(sensitive_attr)
    thresholds = {}
    optimized_predictions = np.zeros_like(y_proba)
    
    # 如果沒有提供目標群組，自動識別弱勢群組
    if target_groups is None:
        # 計算各群組的正預測率（使用默認閾值0.5）
        default_pred = (y_proba >= 0.5).astype(int)
        group_positive_rates = {}
        for g in groups:
            mask = sensitive_attr == g
            group_positive_rates[g] = default_pred[mask].mean()
        
        # 識別弱勢群組（正預測率較低的群組）
        sorted_groups = sorted(groups, key=lambda x: group_positive_rates[x])
        # 使用更严格的标准：只选择正预测率最低的1-2个群组
        num_unprivileged = max(1, len(groups) // 3)
        target_groups = sorted_groups[:num_unprivileged]  # 前1/3為弱勢
    
    print(f"\n阈值优化方法:")
    print(f"目标群组: {target_groups}")
    print(f"优化目标: {objective}")
    
    # 定义评估函数
    def evaluate_thresholds(ths):
        """
        评估给定阈值的公平性指标
        """
        pred = np.zeros_like(y_proba)
        for i in range(len(y_proba)):
            group = sensitive_attr[i]
            pred[i] = 1 if y_proba[i] >= ths.get(group, 0.5) else 0
        
        # 計算各群組的指標
        group_metrics = {}
        for g in groups:
            mask = sensitive_attr == g
            y_true_g = y_true[mask]
            y_pred_g = pred[mask]
            
            if len(y_true_g) > 0:
                cm = confusion_matrix(y_true_g, y_pred_g)
                tn, fp, fn, tp = cm.ravel()
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                pr = (tp + fp) / len(y_true_g) if len(y_true_g) > 0 else 0
                acc = (tp + tn) / len(y_true_g) if len(y_true_g) > 0 else 0
            else:
                tpr = 0
                fpr = 0
                pr = 0
                acc = 0
            
            group_metrics[g] = {
                'tpr': tpr,
                'fpr': fpr,
                'positive_rate': pr,
                'accuracy': acc
            }
        
        # 計算公平性指標
        positive_rates = [m['positive_rate'] for m in group_metrics.values()]
        tprs = [m['tpr'] for m in group_metrics.values()]
        fprs = [m['fpr'] for m in group_metrics.values()]
        accuracies = [m['accuracy'] for m in group_metrics.values()]
        
        dp = max(positive_rates) - min(positive_rates) if positive_rates else 0
        eo = (max(tprs) - min(tprs)) + (max(fprs) - min(fprs)) if tprs else 0
        dir_ratio = min(positive_rates) / max(positive_rates) if max(positive_rates) > 0 else 0
        mean_accuracy = np.mean(accuracies)
        
        # 計算總體準確率
        overall_accuracy = np.mean(pred == y_true)
        
        return {
            'dp': dp,
            'eo': eo,
            'dir': dir_ratio,
            'accuracy': overall_accuracy,
            'mean_accuracy': mean_accuracy,
            'group_metrics': group_metrics
        }
    
    # 為每個群組搜索最優閾值
    best_thresholds = {}
    best_score = float('inf')
    
    # 閾值搜索範圍 - 扩大搜索范围以找到更好的平衡点
    threshold_range = np.arange(0.1, 0.9, 0.05)
    
    # 暴力搜索最優閾值組合
    # 注意：這裡使用簡化的搜索策略，實際應用中可能需要更高效的優化算法
    for th in threshold_range:
        # 為目標群組設置較低的閾值，為其他群組設置不同的高閾值
        for privileged_th in threshold_range:
            current_thresholds = {}
            for g in groups:
                if g in target_groups:
                    current_thresholds[g] = th  # 弱势群体更低的阈值
                else:
                    current_thresholds[g] = privileged_th  # 优势群体更高的阈值
            
            # 評估當前閾值
            metrics = evaluate_thresholds(current_thresholds)
            
            # 根據目標計算分數
            if objective == 'balanced':
                # 平衡多個指標
                score = metrics['dp'] + metrics['eo'] + (1 - metrics['dir']) + 0.5 * (1 - metrics['accuracy'])
            elif objective == 'dp':
                # 優化人口統計平等
                score = metrics['dp'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'eo':
                # 優化機會平等
                score = metrics['eo'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'dir':
                # 優化差異影響比
                score = (1 - metrics['dir']) + 0.3 * (1 - metrics['accuracy'])
            else:
                score = metrics['dp'] + metrics['eo'] + 0.3 * (1 - metrics['accuracy'])
            
            # 更新最優閾值
            if score < best_score:
                best_score = score
                best_thresholds = current_thresholds.copy()
    
    # 精細搜索
    # 在最佳閾值附近進行更精細的搜索
    for g in groups:
        best_th = best_thresholds[g]
        # 更精細的閾值範圍
        fine_range = np.arange(max(0.05, best_th - 0.15), min(0.95, best_th + 0.15), 0.01)
        
        best_fine_score = float('inf')
        best_fine_th = best_th
        
        for th in fine_range:
            current_thresholds = best_thresholds.copy()
            current_thresholds[g] = th
            
            metrics = evaluate_thresholds(current_thresholds)
            
            if objective == 'balanced':
                score = metrics['dp'] + metrics['eo'] + (1 - metrics['dir']) + 0.5 * (1 - metrics['accuracy'])
            elif objective == 'dp':
                score = metrics['dp'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'eo':
                score = metrics['eo'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'dir':
                score = (1 - metrics['dir']) + 0.3 * (1 - metrics['accuracy'])
            else:
                score = metrics['dp'] + metrics['eo'] + 0.3 * (1 - metrics['accuracy'])
            
            if score < best_fine_score:
                best_fine_score = score
                best_fine_th = th
        
        best_thresholds[g] = best_fine_th
    
    thresholds = best_thresholds
    
    # 生成最終預測
    for i in range(len(y_proba)):
        group = sensitive_attr[i]
        optimized_predictions[i] = 1 if y_proba[i] >= thresholds.get(group, 0.5) else 0
    
    # 計算最終的公平性指標
    final_metrics = evaluate_thresholds(thresholds)
    
    print(f"\n最优阈值:")
    for g, th in thresholds.items():
        print(f"  {g}: {th:.3f}")
    
    print(f"\n优化后的公平性指标:")
    print(f"  DP: {final_metrics['dp']:.4f}")
    print(f"  EO: {final_metrics['eo']:.4f}")
    print(f"  DIR: {final_metrics['dir']:.4f}")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  Mean Group Accuracy: {final_metrics['mean_accuracy']:.4f}")
    
    return optimized_predictions, thresholds, final_metrics


def equalized_odds_postprocessing(y_proba, y_true, sensitive_attr):
    """
    概率均等后处理

    通过调整不同群组的阈值，使得各群组的 TPR 和 FPR 相等

    Args:
        y_proba: 预测概率
        y_true: 真实标签
        sensitive_attr: 敏感属性值

    Returns:
        y_adjusted: 调整后的预测
    """
    groups = np.unique(sensitive_attr)
    y_adjusted = np.zeros_like(y_proba, dtype=int)

    # 计算当前的 TPR 和 FPR
    current_metrics = {}
    for g in groups:
        mask = sensitive_attr == g
        y_pred_g = (y_proba >= 0.5).astype(int)
        cm = confusion_matrix(y_true[mask], y_pred_g[mask])
        tn, fp, fn, tp = cm.ravel()

        current_metrics[g] = {
            'TPR': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'FPR': fp / (fp + tn) if (fp + tn) > 0 else 0,
        }

    # 计算平均 TPR 和 FPR
    tpr_values = [m['TPR'] for m in current_metrics.values()]
    fpr_values = [m['FPR'] for m in current_metrics.values()]
    avg_tpr = np.mean(tpr_values)
    avg_fpr = np.mean(fpr_values)

    # 调整阈值
    thresholds = {}
    for g in groups:
        mask = sensitive_attr == g
        y_proba_g = y_proba[mask]

        # 二分搜索最优阈值
        best_th = 0.5
        best_diff = float('inf')

        for th in np.arange(0.2, 0.8, 0.01):
            pred = (y_proba_g >= th).astype(int)
            cm = confusion_matrix(y_true[mask], pred)
            tn, fp, fn, tp = cm.ravel()

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

            diff = abs(tpr - avg_tpr) + abs(fpr - avg_fpr)
            if diff < best_diff:
                best_diff = diff
                best_th = th

        thresholds[g] = best_th

    # 生成最终预测
    for i in range(len(y_proba)):
        group = sensitive_attr[i]
        y_adjusted[i] = 1 if y_proba[i] >= thresholds.get(group, 0.5) else 0

    return y_adjusted, thresholds


def apply_fairness_postprocessing(y_pred, y_proba, sensitive_attr, method='roc', y_true=None, **kwargs):
    """
    應用公平性後處理方法

    Args:
        y_pred: 原始預測
        y_proba: 預測概率
        sensitive_attr: 敏感屬性值
        method: 方法選擇
            - 'roc': 拒絕選項分類
            - 'threshold': 閾值優化
            - 'equalized_odds': 概率均等後處理
        y_true: 真實標籤（用於某些方法）
        **kwargs: 其他方法特定的参数

    Returns:
        y_adjusted: 調整後的預測
        info: 方法信息
    """
    if method == 'roc':
        threshold_low = kwargs.get('threshold_low', 0.3)
        threshold_high = kwargs.get('threshold_high', 0.7)
        direction = kwargs.get('direction', 'favor_unprivileged')
        y_adjusted, info = reject_option_classification(
            y_pred, y_proba, sensitive_attr,
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            direction=direction,
            y_true=y_true
        )
    elif method == 'threshold':
        if y_true is None:
            # 如果没有真实标签，使用预测值作为近似
            y_true = y_pred
        objective = kwargs.get('objective', 'balanced')
        y_adjusted, thresholds, metrics = threshold_optimization(
            y_proba, y_true, sensitive_attr,
            objective=objective
        )
        info = {'thresholds': thresholds, 'metrics': metrics}
    elif method == 'equalized_odds':
        if y_true is None:
            # 如果没有真实标签，使用预测值作为近似
            y_true = y_pred
        y_adjusted, thresholds = equalized_odds_postprocessing(
            y_proba, y_true, sensitive_attr
        )
        info = {'thresholds': thresholds}
    else:
        raise ValueError(f"未知方法: {method}")

    return y_adjusted, info


def _binary_confusion_components(y_true, y_pred):
    """Robust confusion-matrix components for binary tasks."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn, fp, fn, tp


def reject_option_classification(y_pred, y_proba, sensitive_attr,
                                  threshold_low=0.2, threshold_high=0.8,
                                  direction='favor_unprivileged',
                                  y_true=None,
                                  unprivileged_groups=None,
                                  privileged_groups=None,
                                  adjustment_strength=None):
    """
    ROC post-processing (override): supports fixed groups/strength so the
    parameters fitted on validation can be applied on test unchanged.
    """
    y_pred = np.asarray(y_pred).astype(int)
    y_proba = np.asarray(y_proba)
    sensitive_attr = np.asarray(sensitive_attr)
    y_true = None if y_true is None else np.asarray(y_true)

    y_adjusted = y_pred.copy()
    groups = np.unique(sensitive_attr)
    margin_mask = (y_proba > threshold_low) & (y_proba < threshold_high)

    adjustment_info = {
        'total_adjusted': 0,
        'adjusted_from_0_to_1': 0,
        'adjusted_from_1_to_0': 0,
        'by_group': {},
        'privileged_groups': [],
        'unprivileged_groups': [],
        'group_accuracy': {},
        'adjustment_strength': 0.0,
        'threshold_low': threshold_low,
        'threshold_high': threshold_high,
        'direction': direction
    }

    group_positive_rates = {}
    group_accuracies = {}
    for g in groups:
        mask = sensitive_attr == g
        rate = float(y_pred[mask].mean()) if mask.any() else 0.0
        group_positive_rates[g] = rate
        if y_true is not None and mask.any():
            group_accuracies[g] = float(np.mean(y_pred[mask] == y_true[mask]))
        else:
            group_accuracies[g] = 0.5

        adjustment_info['by_group'][g] = {
            'margin_samples': 0,
            'adjusted': 0,
            'positive_rate': rate,
            'count': int(mask.sum()),
            'accuracy': group_accuracies[g]
        }
        adjustment_info['group_accuracy'][g] = group_accuracies[g]

    # Infer groups if not externally provided.
    if unprivileged_groups is None and privileged_groups is None:
        if direction == 'favor_unprivileged':
            sorted_groups = sorted(groups, key=lambda x: group_positive_rates[x])
            num_unprivileged = max(1, len(groups) // 2)
            unprivileged_groups = sorted_groups[:num_unprivileged]
            privileged_groups = sorted_groups[num_unprivileged:]
        else:
            sorted_groups = sorted(groups, key=lambda x: group_positive_rates[x], reverse=True)
            num_privileged = max(1, len(groups) // 2)
            privileged_groups = sorted_groups[:num_privileged]
            unprivileged_groups = sorted_groups[num_privileged:]
    else:
        unprivileged_groups = list(unprivileged_groups or [])
        if privileged_groups is None:
            privileged_groups = [g for g in groups if g not in unprivileged_groups]
        else:
            privileged_groups = list(privileged_groups)

    # Infer adjustment strength if not externally provided.
    if adjustment_strength is None:
        positive_rates = list(group_positive_rates.values())
        rate_diff = max(positive_rates) - min(positive_rates) if len(positive_rates) > 1 else 0.0
        adjustment_strength = min(rate_diff * 2, 0.3)
    adjustment_strength = float(adjustment_strength)

    adjustment_info['privileged_groups'] = privileged_groups
    adjustment_info['unprivileged_groups'] = unprivileged_groups
    adjustment_info['adjustment_strength'] = adjustment_strength

    adjusted_count = 0
    for i in range(len(y_pred)):
        if not margin_mask[i]:
            continue

        group = sensitive_attr[i]
        adjustment_info['by_group'][group]['margin_samples'] += 1

        if direction == 'favor_unprivileged':
            if group in unprivileged_groups and y_pred[i] == 0:
                if y_proba[i] > threshold_low - adjustment_strength:
                    y_adjusted[i] = 1
                    adjustment_info['adjusted_from_0_to_1'] += 1
                    adjustment_info['by_group'][group]['adjusted'] += 1
                    adjusted_count += 1
            elif group in privileged_groups and y_pred[i] == 1:
                if y_proba[i] < threshold_high - adjustment_strength * 0.5:
                    y_adjusted[i] = 0
                    adjustment_info['adjusted_from_1_to_0'] += 1
                    adjustment_info['by_group'][group]['adjusted'] += 1
                    adjusted_count += 1
        else:
            if group in privileged_groups and y_pred[i] == 0:
                if y_proba[i] > threshold_low - adjustment_strength:
                    y_adjusted[i] = 1
                    adjustment_info['adjusted_from_0_to_1'] += 1
                    adjustment_info['by_group'][group]['adjusted'] += 1
                    adjusted_count += 1

    adjustment_info['total_adjusted'] = adjusted_count
    return y_adjusted.astype(int), adjustment_info


def threshold_optimization(y_proba, y_true, sensitive_attr,
                           target_groups=None, objective='balanced'):
    """
    Group-specific threshold optimization (override) with robust binary metrics.
    """
    y_proba = np.asarray(y_proba)
    y_true = np.asarray(y_true).astype(int)
    sensitive_attr = np.asarray(sensitive_attr)

    groups = np.unique(sensitive_attr)
    optimized_predictions = np.zeros_like(y_proba, dtype=int)

    if target_groups is None:
        default_pred = (y_proba >= 0.5).astype(int)
        group_positive_rates = {}
        for g in groups:
            mask = sensitive_attr == g
            group_positive_rates[g] = float(default_pred[mask].mean()) if mask.any() else 0.0
        sorted_groups = sorted(groups, key=lambda x: group_positive_rates[x])
        num_unprivileged = max(1, len(groups) // 3)
        target_groups = sorted_groups[:num_unprivileged]

    def evaluate_thresholds(ths):
        pred = np.zeros_like(y_proba, dtype=int)
        for i in range(len(y_proba)):
            group = sensitive_attr[i]
            pred[i] = 1 if y_proba[i] >= ths.get(group, 0.5) else 0

        group_metrics = {}
        for g in groups:
            mask = sensitive_attr == g
            y_true_g = y_true[mask]
            y_pred_g = pred[mask]
            if len(y_true_g) == 0:
                tpr = 0.0
                fpr = 0.0
                pr = 0.0
                acc = 0.0
            else:
                tn, fp, fn, tp = _binary_confusion_components(y_true_g, y_pred_g)
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                pr = (tp + fp) / len(y_true_g)
                acc = (tp + tn) / len(y_true_g)

            group_metrics[g] = {
                'tpr': tpr,
                'fpr': fpr,
                'positive_rate': pr,
                'accuracy': acc
            }

        positive_rates = [m['positive_rate'] for m in group_metrics.values()]
        tprs = [m['tpr'] for m in group_metrics.values()]
        fprs = [m['fpr'] for m in group_metrics.values()]
        accuracies = [m['accuracy'] for m in group_metrics.values()]

        dp = max(positive_rates) - min(positive_rates) if positive_rates else 0.0
        eo = (max(tprs) - min(tprs)) + (max(fprs) - min(fprs)) if tprs else 0.0
        dir_ratio = min(positive_rates) / max(positive_rates) if max(positive_rates) > 0 else 0.0
        overall_accuracy = float(np.mean(pred == y_true))
        mean_accuracy = float(np.mean(accuracies)) if accuracies else 0.0

        return {
            'dp': dp,
            'eo': eo,
            'dir': dir_ratio,
            'accuracy': overall_accuracy,
            'mean_accuracy': mean_accuracy,
            'group_metrics': group_metrics
        }

    threshold_range = np.arange(0.1, 0.9, 0.05)
    best_thresholds = {}
    best_score = float('inf')

    for th in threshold_range:
        for privileged_th in threshold_range:
            current_thresholds = {}
            for g in groups:
                current_thresholds[g] = th if g in target_groups else privileged_th
            metrics = evaluate_thresholds(current_thresholds)

            if objective == 'balanced':
                score = metrics['dp'] + metrics['eo'] + (1 - metrics['dir']) + 0.5 * (1 - metrics['accuracy'])
            elif objective == 'dp':
                score = metrics['dp'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'eo':
                score = metrics['eo'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'dir':
                score = (1 - metrics['dir']) + 0.3 * (1 - metrics['accuracy'])
            else:
                score = metrics['dp'] + metrics['eo'] + 0.3 * (1 - metrics['accuracy'])

            if score < best_score:
                best_score = score
                best_thresholds = current_thresholds.copy()

    # Fine search near the best point.
    for g in groups:
        best_th = best_thresholds[g]
        fine_range = np.arange(max(0.05, best_th - 0.15), min(0.95, best_th + 0.15), 0.01)
        best_fine_score = float('inf')
        best_fine_th = best_th

        for th in fine_range:
            current_thresholds = best_thresholds.copy()
            current_thresholds[g] = th
            metrics = evaluate_thresholds(current_thresholds)

            if objective == 'balanced':
                score = metrics['dp'] + metrics['eo'] + (1 - metrics['dir']) + 0.5 * (1 - metrics['accuracy'])
            elif objective == 'dp':
                score = metrics['dp'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'eo':
                score = metrics['eo'] + 0.3 * (1 - metrics['accuracy'])
            elif objective == 'dir':
                score = (1 - metrics['dir']) + 0.3 * (1 - metrics['accuracy'])
            else:
                score = metrics['dp'] + metrics['eo'] + 0.3 * (1 - metrics['accuracy'])

            if score < best_fine_score:
                best_fine_score = score
                best_fine_th = th

        best_thresholds[g] = best_fine_th

    for i in range(len(y_proba)):
        group = sensitive_attr[i]
        optimized_predictions[i] = 1 if y_proba[i] >= best_thresholds.get(group, 0.5) else 0

    final_metrics = evaluate_thresholds(best_thresholds)
    return optimized_predictions.astype(int), best_thresholds, final_metrics


if __name__ == '__main__':
    # 測試後處理方法
    np.random.seed(42)
    n = 1000

    y_proba = np.random.random(n)
    y_pred = (y_proba > 0.5).astype(int)
    sensitive_attr = np.random.choice([0, 1], n)

    print("測試後處理方法...")

    # ROC 方法
    y_roc, info_roc = reject_option_classification(y_pred, y_proba, sensitive_attr)
    print(f"\nROC 方法調整樣本數: {info_roc['total_adjusted']}")

    # Equalized Odds 方法
    y_eo, info_eo = equalized_odds_postprocessing(y_proba, y_pred, sensitive_attr)
    print(f"Equalized Odds 方法完成，閾值: {info_eo}")
