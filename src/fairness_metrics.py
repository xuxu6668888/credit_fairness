"""
公平性指標模組
計算各種算法公平性指標
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def demographic_parity(y_pred, sensitive_attr):
    """
    人口統計平等 (Demographic Parity / Statistical Parity)

    定義：P(Y_pred=1 | A=a) = P(Y_pred=1 | A=b) for all a, b

    Args:
        y_pred: 預測結果 (0/1)
        sensitive_attr: 敏感屬性值

    Returns:
        dp: 人口統計平等差值
        dp_group: 各群組的正預測率
    """
    groups = np.unique(sensitive_attr)
    rates = {}

    for g in groups:
        mask = sensitive_attr == g
        rates[g] = y_pred[mask].mean()

    # 計算最大差值
    values = list(rates.values())
    dp = max(values) - min(values)

    return dp, rates


def equalized_odds(y_true, y_pred, sensitive_attr):
    """
    概率均等 (Equalized Odds)

    定義：P(Y_pred=1 | Y=y, A=a) = P(Y_pred=1 | Y=y, A=b) for all a, b, y

    Args:
        y_true: 真實標籤
        y_pred: 預測結果
        sensitive_attr: 敏感屬性值

    Returns:
        eo: 概率均等差值
        eo_group: 各群組在各真實標籤下的真正例率
    """
    groups = np.unique(sensitive_attr)
    results = {}

    for g in groups:
        mask = sensitive_attr == g
        y_true_g = y_true[mask]
        y_pred_g = y_pred[mask]

        # 計算各真實標籤下的正預測率
        results[g] = {
            'TPR_y0': y_pred_g[y_true_g == 0].mean(),  # 負樣本中被預測為正的比例
            'TPR_y1': y_pred_g[y_true_g == 1].mean(),  # 正樣本中被預測為正的比例
        }

    # 計算差值
    tpr0_values = [results[g]['TPR_y0'] for g in groups]
    tpr1_values = [results[g]['TPR_y1'] for g in groups]

    eo = max(tpr0_values) - min(tpr0_values) + max(tpr1_values) - min(tpr1_values)

    return eo, results


def equal_opportunity(y_true, y_pred, sensitive_attr):
    """
    機會平等 (Equal Opportunity)

    定義：P(Y_pred=1 | Y=1, A=a) = P(Y_pred=1 | Y=1, A=b) for all a, b
    （只關注正樣本的預測）

    Args:
        y_true: 真實標籤
        y_pred: 預測結果
        sensitive_attr: 敏感屬性值

    Returns:
        eo: 機會平等差值
        eo_group: 各群組的正樣本預測率
    """
    groups = np.unique(sensitive_attr)
    rates = {}

    for g in groups:
        mask = (sensitive_attr == g) & (y_true == 1)
        if mask.sum() > 0:
            rates[g] = y_pred[mask].mean()
        else:
            rates[g] = 0.0

    values = list(rates.values())
    eo = max(values) - min(values) if len(values) > 1 else 0

    return eo, rates


def treatment_equality(y_true, y_pred, sensitive_attr):
    """
    處理平等 (Treatment Equality)

    定義：錯誤率在群組間相等

    Args:
        y_true: 真實標籤
        y_pred: 預測結果
        sensitive_attr: 敏感屬性值

    Returns:
        te: 處理平等差值
        te_group: 各群組的錯誤率
    """
    groups = np.unique(sensitive_attr)
    rates = {}

    for g in groups:
        mask = sensitive_attr == g
        error_rate = (y_true[mask] != y_pred[mask]).mean()
        rates[g] = error_rate

    values = list(rates.values())
    te = max(values) - min(values)

    return te, rates


def disparate_impact_ratio(y_pred, sensitive_attr):
    """
    差異影響比 (Disparate Impact Ratio)

    定義：最小群組的正預測率 / 最大群組的正預測率
    通常要求 >= 0.8 (4/5 規則)

    Args:
        y_pred: 預測結果
        sensitive_attr: 敏感屬性值

    Returns:
        dir: 差異影響比
    """
    groups = np.unique(sensitive_attr)
    rates = {}

    for g in groups:
        mask = sensitive_attr == g
        rates[g] = y_pred[mask].mean()

    values = list(rates.values())
    dir_value = min(values) / max(values) if max(values) > 0 else 0

    return dir_value, rates


def calculate_all_fairness_metrics(y_true, y_pred, sensitive_attr, verbose=True):
    """
    計算所有公平性指標

    Args:
        y_true: 真實標籤
        y_pred: 預測結果
        sensitive_attr: 敏感屬性值
        verbose: 是否打印結果

    Returns:
        metrics: 包含所有指標的字典
    """
    # 各指標
    dp, dp_rates = demographic_parity(y_pred, sensitive_attr)
    eo, eo_rates = equal_opportunity(y_true, y_pred, sensitive_attr)
    te, te_rates = treatment_equality(y_true, y_pred, sensitive_attr)
    dir_value, dir_rates = disparate_impact_ratio(y_pred, sensitive_attr)

    metrics = {
        'Demographic Parity (DP)': dp,
        'DP Rates': dp_rates,
        'Equal Opportunity (EO)': eo,
        'EO Rates': eo_rates,
        'Treatment Equality (TE)': te,
        'TE Rates': te_rates,
        'Disparate Impact Ratio (DIR)': dir_value,
        'DIR Rates': dir_rates,
    }

    if verbose:
        print("\n" + "="*60)
        print("公平性指標分析結果")
        print("="*60)
        print(f"人口統計平等差 (DP):           {dp:.4f}")
        print(f"機會平等差 (EO):              {eo:.4f}")
        print(f"處理平等差 (TE):              {te:.4f}")
        print(f"差異影響比 (DIR):             {dir_value:.4f}")
        print(f"\n群組詳細數據:")
        print(f"  DP Rates: {dict((k, f'{v:.4f}') for k, v in dp_rates.items())}")
        print(f"  EO Rates: {dict((k, f'{v:.4f}') for k, v in eo_rates.items())}")
        print(f"\n  DIR 解釋: {'符合4/5規則 (≥0.8)' if dir_value >= 0.8 else '存在差異影響問題 (<0.8)'}")

    return metrics


def fairness_metrics_summary(metrics_dict):
    """
    生成公平性指標總結表

    Args:
        metrics_dict: 多個模型/方法的公平性指標

    Returns:
        summary_df: 總結 DataFrame
    """
    summary = []

    for method, metrics in metrics_dict.items():
        row = {
            '方法': method,
            'DP差值': f"{metrics['Demographic Parity (DP)']:.4f}",
            'EO差值': f"{metrics['Equal Opportunity (EO)']:.4f}",
            'DIR比': f"{metrics['Disparate Impact Ratio (DIR)']:.4f}",
            '公平性評估': '較公平' if metrics['Disparate Impact Ratio (DIR)'] >= 0.8 else '存在偏見'
        }
        summary.append(row)

    return pd.DataFrame(summary)


if __name__ == '__main__':
    # 測試
    np.random.seed(42)
    n = 1000

    y_true = np.random.randint(0, 2, n)
    y_pred = (np.random.random(n) > 0.5).astype(int)
    sensitive_attr = np.random.choice(['A', 'B'], n)

    metrics = calculate_all_fairness_metrics(y_true, y_pred, sensitive_attr)



