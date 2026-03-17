"""
反事實分析模組
實現反事實公平性檢驗
"""

import numpy as np
import pandas as pd


def generate_counterfactual_sample(sample, feature_name, new_value, X_train_df):
    """
    生成單個反事實樣本

    通過改變敏感屬性的值，創建"如果...會怎樣"的假設樣本

    Args:
        sample: 原始樣本特徵字典
        feature_name: 要改變的特徵名稱
        new_value: 新的特徵值
        X_train_df: 訓練數據（用於獲取特徵類型信息）

    Returns:
        counterfactual_sample: 反事實樣本
    """
    counterfactual = sample.copy()

    # 檢查特徵是否存在
    if feature_name not in counterfactual:
        raise ValueError(f"特徵 '{feature_name}' 不存在於樣本中")

    # 記錄原始值和新的值
    original_value = counterfactual[feature_name]
    counterfactual[feature_name] = new_value

    return counterfactual, original_value


def generate_counterfactual_dataset(X, feature_name, target_groups, sample_frac=0.1):
    """
    生成反事實數據集

    對部分樣本改變敏感屬性值，創建反事實樣本群體

    支援 One-Hot 編碼後的特徵

    Args:
        X: 原始特徵 DataFrame（可以是 One-Hot 編碼後的）
        feature_name: 敏感屬性名稱（原始名稱，如 'personal_status' 或 'sex'）
        target_groups: 目標群組值列表（原始類別值）
        sample_frac: 採樣比例

    Returns:
        counterfactual_data: 反事實數據集
        original_to_counterfactual: 原始索引到反事實索引的映射
    """
    np.random.seed(42)

    # 檢查是否為 One-Hot 編碼（通過特徵名前綴判斷）
    one_hot_prefix = f"{feature_name}_"
    one_hot_cols = [col for col in X.columns if col.startswith(one_hot_prefix)]
    
    is_one_hot = len(one_hot_cols) > 0
    
    if is_one_hot:
        # One-Hot 編碼：找到對應的類別列
        # 從 X 的列名中提取實際存在的類別
        category_to_col = {}
        col_to_category = {}
        
        for col in X.columns:
            if col.startswith(one_hot_prefix):
                # 提取類別名稱（去掉前綴）
                cat = col[len(one_hot_prefix):]
                category_to_col[cat] = col
                col_to_category[col] = cat
        
        # 從 target_groups 中過濾出實際存在的類別
        valid_target_groups = [tg for tg in target_groups if tg in category_to_col]
        
        if not valid_target_groups:
            return pd.DataFrame(), {}
        
        target_groups = valid_target_groups
    
    # 隨機採樣
    n_samples = int(len(X) * sample_frac)
    
    # 確保 index 可用
    if hasattr(X, 'index'):
        sample_indices = np.random.choice(X.index, min(n_samples, len(X)), replace=False)
    else:
        sample_indices = np.random.choice(range(len(X)), min(n_samples, len(X)), replace=False)

    counterfactual_data = []
    original_to_counterfactual = {}

    for idx in sample_indices:
        if hasattr(X, 'loc'):
            original_sample = X.loc[idx].to_dict()
        else:
            original_sample = dict(zip(X.columns, X.iloc[idx]))

        if is_one_hot:
            # 找到當前樣本所屬的類別
            current_category = None
            for cat, col_name in category_to_col.items():
                if original_sample.get(col_name, 0) == 1:
                    current_category = cat
                    break
            
            if current_category is None:
                continue
                
            # 找到不同的目標類別
            for new_cat in target_groups:
                if new_cat != current_category:
                    cf_sample = original_sample.copy()
                    # 設置新的類別列為 1
                    new_col = category_to_col[new_cat]
                    cf_sample[new_col] = 1
                    # 設置原類別列為 0
                    old_col = category_to_col[current_category]
                    cf_sample[old_col] = 0
                    cf_sample['original_index'] = idx
                    cf_sample['original_value'] = current_category
                    cf_sample['counterfactual_value'] = new_cat
                    counterfactual_data.append(cf_sample)
                    original_to_counterfactual[idx] = len(counterfactual_data) - 1
                    break
        else:
            # 非 One-Hot 編碼
            original_value = original_sample.get(feature_name)
            if original_value is None:
                continue

            # 找到不同的群組值
            for new_value in target_groups:
                if new_value != original_value:
                    cf_sample = original_sample.copy()
                    cf_sample[feature_name] = new_value
                    cf_sample['original_index'] = idx
                    cf_sample['original_value'] = original_value
                    cf_sample['counterfactual_value'] = new_value
                    counterfactual_data.append(cf_sample)
                    original_to_counterfactual[idx] = len(counterfactual_data) - 1
                    break

    return pd.DataFrame(counterfactual_data), original_to_counterfactual


def counterfactual_fairness_test(model, X_original, X_counterfactual, y_original, feature_name):
    """
    反事實公平性檢驗

    比較模型對原始樣本和反事實樣本的預測差異

    Args:
        model: 訓練好的模型
        X_original: 原始特徵矩陣
        X_counterfactual: 反事實特徵矩陣
        y_original: 原始標籤（用於過濾有效樣本）
        feature_name: 敏感屬性名稱

    Returns:
        cf_results: 反事實分析結果
    """
    # 預測
    y_pred_original = model.predict(X_original)
    y_pred_counterfactual = model.predict(X_counterfactual)

    # 計算預測差異
    prediction_diff = y_pred_counterfactual - y_pred_original

    # 統計分析
    same_predictions = (y_pred_original == y_pred_counterfactual).sum()
    diff_predictions = (y_pred_original != y_pred_counterfactual).sum()
    total = len(y_pred_original)

    # 計算反事實公平性指標
    # 如果模型是反事實公平的，預測應該相同
    cf_fairness_rate = same_predictions / total if total > 0 else 0

    # 按原始標籤分組分析
    results_by_label = {}
    for label in [0, 1]:
        mask = y_original == label
        if mask.sum() > 0:
            same_rate = (y_pred_original[mask] == y_pred_counterfactual[mask]).mean()
            results_by_label[label] = {
                'sample_count': mask.sum(),
                'same_prediction_rate': same_rate
            }

    # 按預測類別分組分析
    results_by_pred = {}
    for pred in [0, 1]:
        mask = y_pred_original == pred
        if mask.sum() > 0:
            same_rate = (y_pred_original[mask] == y_pred_counterfactual[mask]).mean()
            results_by_pred[pred] = {
                'sample_count': mask.sum(),
                'same_prediction_rate': same_rate
            }

    cf_results = {
        'total_samples': total,
        'same_predictions': same_predictions,
        'different_predictions': diff_predictions,
        'cf_fairness_rate': cf_fairness_rate,
        'results_by_true_label': results_by_label,
        'results_by_prediction': results_by_pred,
        'prediction_changes': prediction_diff,
    }

    return cf_results


def print_counterfactual_analysis(results, sensitive_feature):
    """
    打印反事實分析結果
    """
    print("\n" + "="*60)
    print(f"反事實公平性檢驗結果（敏感屬性: {sensitive_feature}）")
    print("="*60)
    print(f"樣本總數:        {results['total_samples']}")
    print(f"預測相同樣本數:  {results['same_predictions']}")
    print(f"預測不同樣本數:  {results['different_predictions']}")
    print(f"反事實公平率:    {results['cf_fairness_rate']:.4f}")
    print(f"\n解釋: {results['cf_fairness_rate']:.2%} 的樣本在改變敏感屬性後獲得相同預測")

    print("\n按真實標籤分組:")
    for label, data in results['results_by_true_label'].items():
        label_name = '好客戶' if label == 1 else '壞客戶'
        print(f"  {label_name}: {data['sample_count']} 樣本, 相同預測率: {data['same_prediction_rate']:.4f}")

    print("\n結論:")
    if results['cf_fairness_rate'] >= 0.9:
        print("  ✓ 模型接近反事實公平")
    elif results['cf_fairness_rate'] >= 0.7:
        print("  △ 模型部分滿足反事實公平")
    else:
        print("  ✗ 模型存在反事實不公平問題")

    return results['cf_fairness_rate']


def analyze_feature_discrimination(model, X, feature_names, feature_importance):
    """
    分析特定特徵對預測的影響程度

    Args:
        model: 訓練好的模型
        X: 特徵矩陣
        feature_names: 特徵名稱列表
        feature_importance: 特徵重要性 DataFrame

    Returns:
        discrimination_analysis: 歧視性分析結果
    """
    # 找出與敏感屬性相關的特徵
    sensitive_features = ['personal_status', 'job', 'housing', 'property_magnitude',
                          'sex', 'race', 'age', 'foreign_worker']

    discrimination_report = {
        'sensitive_features_in_model': [],
        'other_features': [],
        'total_sensitive_importance': 0,
        'total_importance': feature_importance['importance'].sum(),
    }

    for idx, row in feature_importance.iterrows():
        feature = row['feature']
        importance = row['importance']

        # 檢查是否為敏感特徵（包含在名稱中）
        is_sensitive = any(sf.lower() in feature.lower() for sf in sensitive_features)

        if is_sensitive:
            discrimination_report['sensitive_features_in_model'].append({
                'feature': feature,
                'importance': importance,
                'ratio': importance / discrimination_report['total_importance']
            })
            discrimination_report['total_sensitive_importance'] += importance
        else:
            discrimination_report['other_features'].append({
                'feature': feature,
                'importance': importance
            })

    return discrimination_report


if __name__ == '__main__':
    # 測試反事實分析
    from data_loader import load_data
    from preprocessing import preprocess_data
    from models import train_logistic_regression

    data = load_data('german')
    processed = preprocess_data(data['X'], data['y'])
    model = train_logistic_regression(processed['X_train'], processed['y_train'])

    # 模擬反事實數據
    n_test = 100
    X_test_cf = processed['X_test'][:n_test].copy()

    # 改變部分特徵（模擬改變敏感屬性）
    # 這裡需要根據實際特徵名稱來改變
    # 簡單測試：反事實公平性檢驗
    print("反事實分析測試...")
