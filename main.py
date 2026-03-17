"""
閲戣瀺淇¤捶鍏钩鎬у垎鏋愪富妯″潡
鏀寔澶氭暟鎹泦鐨勫叕骞虫€у垎鏋愬疄楠?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

# 瀵煎叆鑷畾涔夋ā鍧?
from src.data_loader import load_data
from src.data_split import create_train_val_test_split, build_split_manifest, export_split_manifest
from src.fairness_preprocessing import fair_preprocess_data, preprocess_from_splits
from src.models import train_all_baselines, evaluate_model, get_feature_importance
from src.fairness_models import train_fair_models
from src.fairness_metrics import calculate_all_fairness_metrics
from src.counterfactual import counterfactual_fairness_test, generate_counterfactual_dataset, print_counterfactual_analysis
from src.postprocessing import reject_option_classification, threshold_optimization
from src.federated import train_federated_gb
from src.federated_simulation import (
    run_federated_style_gb,
    run_round_based_federated_ablations,
)
from src.prediction_artifacts import build_and_export_prediction_artifact
from src.federated_reporting import (
    build_federated_comparison_rows,
    export_client_metadata,
    export_federated_comparison,
    export_federated_round_history,
    export_federated_round_histories,
    plot_federated_comparison,
    plot_federated_round_history,
    plot_federated_round_histories,
)


def setup_plotting():
    """
    璁剧疆缁樺浘鍙傛暟
    """
    # Use default matplotlib settings (English only)
    plt.rcParams.update(plt.rcParamsDefault)
    plt.style.use('seaborn-v0_8')
    # 浣跨敤鏇翠赴瀵岀殑璋冭壊鏉?
    sns.set_palette("tab10")


def _get_sensitive_attr(dataset_name):
    """
    Return sensitive attribute column by dataset name.
    """
    return 'personal_status' if dataset_name == 'german' else 'sex'


def _prediction_summary(y_true, y_pred, y_proba=None):
    """
    Build common performance summary including confusion-matrix components.
    """
    summary = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc': roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan
    }

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = np.nan

    summary.update({
        'tn': int(tn) if not np.isnan(tn) else np.nan,
        'fp': int(fp) if not np.isnan(fp) else np.nan,
        'fn': int(fn) if not np.isnan(fn) else np.nan,
        'tp': int(tp) if not np.isnan(tp) else np.nan
    })
    return summary


def _legacy_run_experiment(dataset_name, random_state=42):
    """
    杩愯鍗曚釜鏁版嵁闆嗙殑鍏钩鎬у垎鏋愬疄楠?
    """
    print("="*80)
    print(f"鏁版嵁闆? {dataset_name} 鍏钩鎬у垎鏋愬疄楠?")
    print("="*80)

    # 1. 鍔犺浇鏁版嵁
    print("\n[1] 鍔犺浇鏁版嵁...")
    data = load_data(dataset_name)
    print(f"鏁版嵁闆? {data['info']['name']}")
    print(f"鏍锋湰鏁? {data['info']['samples']}, 姝ｆ牱鏈巼: {data['info']['positive_rate']:.2%}")

    # 2. 鏁版嵁棰勫鐞?
    print("\n[2] 鏁版嵁棰勫鐞?..")
    # 鏍规嵁鏁版嵁闆嗛€夋嫨鍚堥€傜殑鏁忔劅灞炴€?
    sensitive_attr = _get_sensitive_attr(dataset_name)
        
    processed = fair_preprocess_data(
        data['X'], data['y'], sensitive_attr,
        feature_selection=True,
        correlation_threshold=0.7,
        data_balancing=True,
        balancing_method='smote',
        random_state=random_state
    )
    print(f"璁粌闆? {processed['X_train'].shape[0]} 鏍锋湰")
    print(f"娴嬭瘯闆? {processed['X_test'].shape[0]} 鏍锋湰")

    # 3. 璁粌鍩哄噯妯″瀷
    print("\n[3] 璁粌鍩哄噯妯″瀷...")
    models = train_all_baselines(processed['X_train'], processed['y_train'])

    # 4. 璁粌鍏钩鎬ф劅鐭ユā鍨?
    print("\n[4] 璁粌鍏钩鎬ф劅鐭ユā鍨?..")
    # 鎻愬彇鏁忔劅灞炴€?
    if 'X_train_raw' in processed:
        sensitive_train = processed['X_train_raw'][sensitive_attr].values
    else:
        # 澶囩敤鏂规
        sensitive_train = None
    
    if dataset_name == 'adult':
        if sensitive_train is None:
            print("\n[FL] Missing sensitive attribute, skip FederatedGB.")
        elif 'X_train_raw' not in processed or 'y_train_raw' not in processed:
            print("\n[FL] Missing raw training data, skip FederatedGB.")
        else:
            try:
                raw_full = processed.get('X_train_full', processed['X_train_raw'])
                if raw_full is None or 'hours-per-week' not in raw_full.columns:
                    print("\n[FL] hours-per-week not found in raw features, skip FederatedGB.")
                else:
                    X_train_raw_processed = processed['preprocessor'].transform(
                        processed['X_train_raw']
                    )
                    fed_model = train_federated_gb(
                        X_train_raw_processed,
                        processed['y_train_raw'],
                        sensitive_train,
                        raw_full,
                        num_clients=3,
                        random_state=random_state
                    )
                    models['FederatedGB'] = fed_model
                    print("\n[FL] FederatedGB added for evaluation.")
            except Exception as e:
                print(f"\n[FL] FederatedGB training failed: {str(e)}")

    fair_models = train_fair_models(
        processed['X_train'], processed['y_train'],
        sensitive_attr=sensitive_train
    )
    
    # 鍚堝苟鎵€鏈夋ā鍨?
    all_models = {**models, **fair_models}

    return data, processed, all_models, sensitive_attr


def _legacy_run_fairness_improvement(model_name, base_model, X_test, y_test, sensitive_test):
    """
    瀵瑰崟涓ā鍨嬭繘琛屽叕骞虫€ф敼杩涘疄楠岋紙闃堝€间紭鍖?+ 鎷掔粷閫夐」鍒嗙被锛?
    """
    improvement_results = {}
    
    y_prob_base = base_model.predict_proba(X_test)[:, 1]
    y_pred_base = base_model.predict(X_test)
    base_performance = _prediction_summary(y_test, y_pred_base, y_prob_base)
    fairness_base = calculate_all_fairness_metrics(y_test, y_pred_base, sensitive_test)
    
    print(f"\n--- {model_name} 鍏钩鎬ф敼杩?---")
    print("鍘熷鍏钩鎬ф寚鏍?")
    print(f"  浜哄彛缁熻骞充环宸紓: {fairness_base['Demographic Parity (DP)']:.4f}")
    print(f"  鏈轰細骞崇瓑宸紓: {fairness_base['Equal Opportunity (EO)']:.4f}")
    print(f"  涓嶅悓褰卞搷姣旂巼: {fairness_base['Disparate Impact Ratio (DIR)']:.4f}")
    
    print("\n1. 闃堝€间紭鍖?..")
    try:
        y_pred_opt, thresholds, metrics = threshold_optimization(
            y_prob_base, y_test, sensitive_test,
            objective='dp'
        )
        performance_opt = _prediction_summary(y_test, y_pred_opt, y_prob_base)
        
        fairness_opt = calculate_all_fairness_metrics(
            y_test, y_pred_opt, sensitive_test
        )
        print("浼樺寲鍚庡叕骞虫€ф寚鏍?")
        print(f"  浜哄彛缁熻骞充环宸紓: {fairness_opt['Demographic Parity (DP)']:.4f}")
        print(f"  鏈轰細骞崇瓑宸紓: {fairness_opt['Equal Opportunity (EO)']:.4f}")
        print(f"  涓嶅悓褰卞搷姣旂巼: {fairness_opt['Disparate Impact Ratio (DIR)']:.4f}")
        
        improvement_results['threshold_optimization'] = {
            'model': model_name,
            'thresholds': thresholds,
            'metrics': metrics,
            'performance_before': base_performance,
            'performance_after': performance_opt,
            'fairness_before': fairness_base,
            'fairness_after': fairness_opt
        }
    except Exception as e:
        print(f"闃堝€间紭鍖栧け璐? {str(e)}")
    
    print("\n2. 鎷掔粷閫夐」鍒嗙被...")
    try:
        y_pred_roc, roc_params = reject_option_classification(
            y_pred_base, y_prob_base, sensitive_test,
            threshold_low=0.3,
            threshold_high=0.7,
            direction='favor_unprivileged',
            y_true=y_test
        )
        performance_roc = _prediction_summary(y_test, y_pred_roc, y_prob_base)
        
        fairness_roc = calculate_all_fairness_metrics(
            y_test, y_pred_roc, sensitive_test
        )
        print("ROC鍚庡叕骞虫€ф寚鏍?")
        print(f"  浜哄彛缁熻骞充环宸紓: {fairness_roc['Demographic Parity (DP)']:.4f}")
        print(f"  鏈轰細骞崇瓑宸紓: {fairness_roc['Equal Opportunity (EO)']:.4f}")
        print(f"  涓嶅悓褰卞搷姣旂巼: {fairness_roc['Disparate Impact Ratio (DIR)']:.4f}")
        
        improvement_results['reject_option_classification'] = {
            'model': model_name,
            'params': roc_params,
            'performance_before': base_performance,
            'performance_after': performance_roc,
            'fairness_before': fairness_base,
            'fairness_after': fairness_roc
        }
    except Exception as e:
        print(f"鎷掔粷閫夐」鍒嗙被澶辫触: {str(e)}")
    
    return improvement_results


def run_experiment(dataset_name, random_state=42):
    """Run one dataset experiment with strict train/validation/test workflow."""
    print("="*80)
    print(f"Dataset: {dataset_name} fairness analysis")
    print("="*80)

    print("\n[1] Loading data...")
    data = load_data(dataset_name)
    print(f"Dataset: {data['info']['name']}")
    print(f"Samples: {data['info']['samples']}, positive rate: {data['info']['positive_rate']:.2%}")

    print("\n[2] Creating explicit train/val/test split...")
    sensitive_attr = _get_sensitive_attr(dataset_name)
    split_result = create_train_val_test_split(
        data['X'],
        data['y'],
        test_size=0.2,
        val_size=0.2,
        random_state=random_state,
        stratify=True,
    )
    split_manifest = build_split_manifest(split_result['indices'], dataset_name)
    split_manifest_path = os.path.join(
        'results', 'artifacts', 'splits', f'{dataset_name}_split_manifest.csv'
    )
    export_split_manifest(split_manifest, split_manifest_path)
    print(f"Split manifest saved: {split_manifest_path}")

    print("\n[3] Fair preprocessing from splits...")
    processed = preprocess_from_splits(
        split_result['splits'],
        sensitive_attr=sensitive_attr,
        feature_selection=True,
        correlation_threshold=0.7,
        data_balancing=True,
        balancing_method='smote',
        random_state=random_state
    )
    processed['split_manifest_path'] = split_manifest_path
    processed['split_indices'] = split_result['indices']
    print(f"Train size: {processed['X_train'].shape[0]}")
    print(f"Validation size: {processed['X_val'].shape[0]}")
    print(f"Test size: {processed['X_test'].shape[0]}")

    print("\n[4] Training baseline models...")
    models = train_all_baselines(processed['X_train'], processed['y_train'])

    print("\n[5] Training fairness-aware models...")
    sensitive_train = processed['X_train_raw'][sensitive_attr].values if 'X_train_raw' in processed else None

    if dataset_name == 'adult':
        if sensitive_train is None:
            print("\n[FL] Missing sensitive attribute, skip federated-style models.")
        else:
            try:
                X_train_fed_raw = processed.get('X_train_unbalanced_raw', processed['X_train_raw'])
                y_train_fed_raw = processed.get('y_train_unbalanced_raw', processed['y_train_raw'])
                sensitive_train_fed = X_train_fed_raw[sensitive_attr].values
                raw_full = processed.get('X_train_full', X_train_fed_raw)

                if raw_full is None or 'hours-per-week' not in raw_full.columns:
                    print("\n[FL] hours-per-week not found in raw features, skip federated-style models.")
                else:
                    X_train_raw_processed = processed['preprocessor'].transform(X_train_fed_raw)
                    fed_model = run_federated_style_gb(
                        X_train_raw_processed,
                        y_train_fed_raw,
                        sensitive_train_fed,
                        raw_full,
                        num_clients=3,
                        random_state=random_state
                    )
                    models['FederatedStyleGB'] = fed_model
                    print("\n[FL] FederatedStyleGB added for evaluation.")

                    sensitive_eval_round = None
                    if (
                        'X_test_raw' in processed
                        and sensitive_attr in processed['X_test_raw'].columns
                    ):
                        sensitive_eval_round = processed['X_test_raw'][sensitive_attr].values

                    round_based_models = run_round_based_federated_ablations(
                        X_train=X_train_raw_processed,
                        y_train=y_train_fed_raw,
                        sensitive=sensitive_train_fed,
                        raw_X_train=raw_full,
                        X_eval=processed.get('X_test'),
                        y_eval=processed.get('y_test'),
                        sensitive_eval=sensitive_eval_round,
                        random_state=random_state,
                    )
                    models.update(round_based_models)
                    print("\n[FL] Round-based federated ablations added for evaluation.")
            except Exception as e:
                print(f"\n[FL] Federated-style model training failed: {str(e)}")

    fair_models = train_fair_models(
        processed['X_train'], processed['y_train'], sensitive_attr=sensitive_train
    )
    all_models = {**models, **fair_models}
    return data, processed, all_models, sensitive_attr


def _apply_group_thresholds(y_proba, sensitive_attr, thresholds, default_threshold=0.5):
    """Apply group-specific thresholds to probabilities."""
    y_proba = np.asarray(y_proba)
    sensitive_attr = np.asarray(sensitive_attr)
    y_pred = np.zeros_like(y_proba, dtype=int)

    for i in range(len(y_proba)):
        group = sensitive_attr[i]
        y_pred[i] = 1 if y_proba[i] >= thresholds.get(group, default_threshold) else 0
    return y_pred


def _select_roc_params_on_validation(y_pred_val, y_prob_val, y_val, sensitive_val):
    """Tune ROC hyperparameters strictly on validation data."""
    best = None
    best_score = float('inf')

    low_candidates = [0.2, 0.3, 0.4]
    high_candidates = [0.6, 0.7, 0.8]
    directions = ['favor_unprivileged', 'favor_privileged']

    for threshold_low in low_candidates:
        for threshold_high in high_candidates:
            if threshold_low >= threshold_high:
                continue
            for direction in directions:
                y_pred_roc_val, roc_info_val = reject_option_classification(
                    y_pred_val,
                    y_prob_val,
                    sensitive_val,
                    threshold_low=threshold_low,
                    threshold_high=threshold_high,
                    direction=direction,
                    y_true=y_val
                )
                fairness_val = calculate_all_fairness_metrics(
                    y_val, y_pred_roc_val, sensitive_val, verbose=False
                )
                perf_val = _prediction_summary(y_val, y_pred_roc_val, y_prob_val)
                score = abs(fairness_val['Demographic Parity (DP)']) + 0.3 * (1 - perf_val['accuracy'])

                if score < best_score:
                    best_score = score
                    best = {
                        'threshold_low': threshold_low,
                        'threshold_high': threshold_high,
                        'direction': direction,
                        'validation_score': score,
                        'validation_performance': perf_val,
                        'validation_fairness': fairness_val,
                        'validation_info': roc_info_val
                    }

    return best


def run_fairness_improvement(model_name, base_model,
                             X_val, y_val, sensitive_val,
                             X_test, y_test, sensitive_test):
    """
    Fairness post-processing without test leakage:
    all tuning is done on validation, test is used only for final report.
    """
    improvement_results = {}

    y_prob_val = base_model.predict_proba(X_val)[:, 1]
    y_pred_val = base_model.predict(X_val)
    y_prob_test = base_model.predict_proba(X_test)[:, 1]
    y_pred_test = base_model.predict(X_test)

    base_performance_val = _prediction_summary(y_val, y_pred_val, y_prob_val)
    base_performance_test = _prediction_summary(y_test, y_pred_test, y_prob_test)
    fairness_base_val = calculate_all_fairness_metrics(y_val, y_pred_val, sensitive_val, verbose=False)
    fairness_base_test = calculate_all_fairness_metrics(y_test, y_pred_test, sensitive_test, verbose=False)

    print(f"\n--- {model_name} 鍏钩鎬ф敼杩涳紙Validation 璋冨弬 / Test 璇勪及锛?--")
    print("娴嬭瘯闆嗗熀绾垮叕骞虫€?")
    print(f"  DP: {fairness_base_test['Demographic Parity (DP)']:.4f}")
    print(f"  EO: {fairness_base_test['Equal Opportunity (EO)']:.4f}")
    print(f"  DIR: {fairness_base_test['Disparate Impact Ratio (DIR)']:.4f}")

    print("\n1. 闃堝€间紭鍖栵紙鍦?validation 涓婃嫙鍚堬級...")
    try:
        _, thresholds, tuning_metrics = threshold_optimization(
            y_prob_val, y_val, sensitive_val, objective='dp'
        )
        y_pred_opt_test = _apply_group_thresholds(y_prob_test, sensitive_test, thresholds)
        performance_opt_test = _prediction_summary(y_test, y_pred_opt_test, y_prob_test)
        fairness_opt_test = calculate_all_fairness_metrics(
            y_test, y_pred_opt_test, sensitive_test, verbose=False
        )

        improvement_results['threshold_optimization'] = {
            'model': model_name,
            'tuned_on': 'validation',
            'thresholds': thresholds,
            'metrics': tuning_metrics,
            'performance_before': base_performance_test,
            'performance_after': performance_opt_test,
            'fairness_before': fairness_base_test,
            'fairness_after': fairness_opt_test,
            'validation_performance_before': base_performance_val,
            'validation_fairness_before': fairness_base_val
        }
    except Exception as e:
        print(f"闃堝€间紭鍖栧け璐? {str(e)}")

    print("\n2. ROC 鍚庡鐞嗭紙鍦?validation 涓婇€夊弬鏁帮級...")
    try:
        best_roc = _select_roc_params_on_validation(y_pred_val, y_prob_val, y_val, sensitive_val)
        if best_roc is not None:
            roc_info_val = best_roc['validation_info']
            y_pred_roc_test, roc_info_test = reject_option_classification(
                y_pred_test,
                y_prob_test,
                sensitive_test,
                threshold_low=best_roc['threshold_low'],
                threshold_high=best_roc['threshold_high'],
                direction=best_roc['direction'],
                y_true=None,
                unprivileged_groups=roc_info_val.get('unprivileged_groups'),
                privileged_groups=roc_info_val.get('privileged_groups'),
                adjustment_strength=roc_info_val.get('adjustment_strength')
            )
            performance_roc_test = _prediction_summary(y_test, y_pred_roc_test, y_prob_test)
            fairness_roc_test = calculate_all_fairness_metrics(
                y_test, y_pred_roc_test, sensitive_test, verbose=False
            )

            improvement_results['reject_option_classification'] = {
                'model': model_name,
                'tuned_on': 'validation',
                'params': {
                    'threshold_low': best_roc['threshold_low'],
                    'threshold_high': best_roc['threshold_high'],
                    'direction': best_roc['direction'],
                    'unprivileged_groups': roc_info_val.get('unprivileged_groups'),
                    'privileged_groups': roc_info_val.get('privileged_groups'),
                    'adjustment_strength': roc_info_val.get('adjustment_strength')
                },
                'validation_selection_score': best_roc['validation_score'],
                'validation_performance_after': best_roc['validation_performance'],
                'validation_fairness_after': best_roc['validation_fairness'],
                'performance_before': base_performance_test,
                'performance_after': performance_roc_test,
                'fairness_before': fairness_base_test,
                'fairness_after': fairness_roc_test,
                'applied_info': roc_info_test
            }
    except Exception as e:
        print(f"ROC 鍚庡鐞嗗け璐? {str(e)}")

    return improvement_results


def _legacy_main(datasets=['german', 'adult'], random_state=42):
    """
    涓诲嚱鏁帮細杩愯澶氫釜鏁版嵁闆嗙殑鍏钩鎬у垎鏋愬疄楠?
    """
    setup_plotting()
    
    print("="*80)
    print("閲戣瀺淇¤捶鍏钩鎬у垎鏋愬疄楠?- 澶氭暟鎹泦姣旇緝")
    print("="*80)
    
    all_results = {}
    
    # 閬嶅巻鎵€鏈夋暟鎹泦
    for dataset_name in datasets:
        try:
            data, processed, all_models, sensitive_attr = run_experiment(dataset_name, random_state)
            all_metrics = {}
            model_performance = {}
            
            # 5. 妯″瀷璇勪及
            print("\n[5] 妯″瀷璇勪及...")
            for name, model in all_models.items():
                print(f"\n--- {name} ---")
                metrics, cm, y_pred, y_proba = evaluate_model(model, processed['X_test'], processed['y_test'], name)
                all_metrics[name] = metrics
                model_performance[name] = _prediction_summary(processed['y_test'], y_pred, y_proba)

            # 7. 鍏钩鎬у垎鏋?
            print("\n[6] 鍏钩鎬у垎鏋?..")
            fairness_results = {}
            if 'X_test_raw' in processed:
                sensitive_test = processed['X_test_raw'][sensitive_attr].values
            else:
                # 澶囩敤鏂规锛氫娇鐢ㄥ鐞嗗悗鐨勭壒寰?
                sensitive_test = processed['X_test']['sex'].values if 'sex' in processed['X_test'].columns else None

            for name, model in all_models.items():
                print(f"\n--- {name} 鍏钩鎬у垎鏋?---")
                y_pred = model.predict(processed['X_test'])
                fairness_metrics = calculate_all_fairness_metrics(
                    processed['y_test'], y_pred, sensitive_test
                )
                fairness_results[name] = fairness_metrics

            # 8. 鐗瑰緛閲嶈鎬у垎鏋?
            print("\n[7] 鐗瑰緛閲嶈鎬у垎鏋?..")
            feature_importance_results = {}
            for name, model in all_models.items():
                if hasattr(model, 'feature_importances_') or hasattr(model, 'coef_'):
                    # 鏍规嵁妯″瀷绫诲瀷閫夋嫨姝ｇ‘鐨勫弬鏁?
                    if 'LogisticRegression' in name:
                        model_type = 'lr'
                    elif 'RandomForest' in name or 'GradientBoosting' in name:
                        model_type = 'rf'
                    else:
                        # 榛樿浣跨敤rf绫诲瀷
                        model_type = 'rf'
                    
                    importances = get_feature_importance(model, processed['feature_names'], model_type=model_type)
                    feature_importance_results[name] = importances
                    print(f"\n--- {name} Top 10 閲嶈鐗瑰緛 ---")
                    print(importances.head(10))

            # 9. 鍙嶄簨瀹炲叕骞虫€ф楠?
            print("\n[8] 鍙嶄簨瀹炲叕骞虫€ф楠?..")
            counterfactual_results = {}
            if 'LogisticRegression' in all_models:
                print("\n浣跨敤 LogisticRegression 杩涜鍙嶄簨瀹炲垎鏋?..")
                
                sensitive_feature = 'sex' if dataset_name == 'adult' else 'personal_status'
                
                X_test_data = processed['X_test']
                feature_names = processed.get('feature_names', None)
                
                # 杞崲涓哄瘑闆嗘暟缁勶紙澶勭悊绋€鐤忕煩闃碉級
                from scipy import sparse
                if sparse.issparse(X_test_data):
                    X_test_dense = X_test_data.toarray()
                elif hasattr(X_test_data, 'toarray'):
                    X_test_dense = X_test_data.toarray()
                else:
                    X_test_dense = np.array(X_test_data)
                
                # 杞崲涓哄甫绱㈠紩鐨?DataFrame
                X_test_df = pd.DataFrame(X_test_dense, columns=feature_names)
                X_test_df.index = range(len(X_test_df))
                
                # 鑾峰彇鏁忔劅鐗瑰緛鐨勫敮涓€鍊间綔涓虹洰鏍囩粍锛堜粠鍘熷鏁版嵁锛?
                if 'X_test_raw' in processed and sensitive_feature in processed['X_test_raw'].columns:
                    target_groups = list(processed['X_test_raw'][sensitive_feature].unique())
                else:
                    target_groups = [0, 1]
                
                if len(target_groups) >= 2:
                    # 鐢熸垚鍙嶄簨瀹炴暟鎹泦
                    try:
                        cf_data, cf_mapping = generate_counterfactual_dataset(
                            X_test_df, 
                            feature_name=sensitive_feature,
                            target_groups=target_groups
                        )
                        
                        # 鍑嗗鍙嶄簨瀹炲垎鏋愭暟鎹?
                        if not cf_data.empty:
                            # 绉婚櫎鍏冩暟鎹垪
                            meta_cols = ['original_index', 'original_value', 'counterfactual_value']
                            X_counterfactual = cf_data.drop([c for c in meta_cols if c in cf_data.columns], axis=1)
                            
                            # 纭繚鐗瑰緛鍒楅『搴忎竴鑷达紝浣跨敤鍘熷鍒楀悕
                            if list(X_counterfactual.columns) != list(X_test_df.columns):
                                X_counterfactual = X_counterfactual.reindex(columns=X_test_df.columns, fill_value=0)
                            
                            # 鑾峰彇瀵瑰簲鐨勫師濮嬫牱鏈储寮?
                            original_indices = cf_data['original_index'].values
                            X_original_matched = X_test_dense[original_indices]
                            y_original_matched = processed['y_test'].values[original_indices]
                            
                            # 鍙嶄簨瀹炲叕骞虫€ф楠?
                            cf_fairness = counterfactual_fairness_test(
                                all_models['LogisticRegression'], 
                                X_original_matched, 
                                X_counterfactual.values, 
                                y_original_matched, 
                                feature_name=sensitive_feature
                            )
                            counterfactual_results['LogisticRegression'] = cf_fairness
                            print_counterfactual_analysis(cf_fairness, sensitive_feature)
                    except Exception as cf_e:
                        print(f"鍙嶄簨瀹炲垎鏋愬嚭閿? {str(cf_e)}")
                        import traceback
                        traceback.print_exc()
                else:
                    print(f"璀﹀憡: 鏁忔劅鐗瑰緛 '{sensitive_feature}' 鐨勫敮涓€鍊间笉瓒筹紝鏃犳硶鐢熸垚鍙嶄簨瀹?")

            # 10. 鍏钩鎬ф敼杩涘疄楠?
            print("\n[9] 鍏钩鎬ф敼杩涘疄楠?..")
            improvement_results = {}

            if 'RandomForest' in all_models:
                rf_improvements = run_fairness_improvement(
                    'RandomForest',
                    all_models['RandomForest'],
                    processed['X_test'],
                    processed['y_test'],
                    sensitive_test
                )
                for key, value in rf_improvements.items():
                    improvement_results[key] = value

            # FederatedGB 鍏钩鎬ф敼杩?
            if 'FederatedGB' in all_models:
                fedgb_improvements = run_fairness_improvement(
                    'FederatedGB',
                    all_models['FederatedGB'],
                    processed['X_test'],
                    processed['y_test'],
                    sensitive_test
                )
                for key, value in fedgb_improvements.items():
                    improvement_results[f'{key}_fedgb'] = value

            all_results[dataset_name] = {
                'metrics': all_metrics,
                'model_performance': model_performance,
                'fairness': fairness_results,
                'feature_importance': feature_importance_results,
                'counterfactual': counterfactual_results,
                'improvement': improvement_results
            }
            
            print(f"\n鏁版嵁闆?{dataset_name} 鍒嗘瀽瀹屾垚锛?")
            print("="*80)
            
        except Exception as e:
            print(f"\n鏁版嵁闆?{dataset_name} 鍒嗘瀽澶辫触: {str(e)}")
            print("="*80)
    
    # 11. 缁撴灉姣旇緝
    print("\n[10] 澶氭暟鎹泦缁撴灉姣旇緝...")
    if len(all_results) > 1:
        # 绠€鍗曟瘮杈冨悇鏁版嵁闆嗙殑鏈€浣虫ā鍨?
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            print(f"\n--- {metric} 姣旇緝 ---")
            for dataset, results in all_results.items():
                best_model = max(results['metrics'], key=lambda x: results['metrics'][x].get(metric, 0))
                best_value = results['metrics'][best_model].get(metric, 0)
                print(f"{dataset}: {best_model} = {best_value:.4f}")
        
        # 鍏钩鎬ф瘮杈?
        print("\n--- 鍏钩鎬ф瘮杈?---")
        for dataset, results in all_results.items():
            best_fair_model = min(results['fairness'], 
                               key=lambda x: abs(results['fairness'][x].get('Demographic Parity (DP)', 1)))
            best_fair_value = results['fairness'][best_fair_model].get('Demographic Parity (DP)', 1)
            print(f"{dataset}: {best_fair_model} (浜哄彛缁熻骞充环宸紓: {best_fair_value:.4f})")
    
    return all_results


def main(datasets=['german', 'adult'], random_state=42):
    """
    Main experiment entry (override): strict validation tuning and test-only reporting.
    """
    setup_plotting()

    print("="*80)
    print("Credit fairness analysis - multi-dataset comparison")
    print("="*80)

    all_results = {}

    for dataset_name in datasets:
        try:
            data, processed, all_models, sensitive_attr = run_experiment(dataset_name, random_state)
            all_metrics = {}
            model_performance = {}
            prediction_artifact_paths = {}

            print("\n[5] Model evaluation on test...")
            for name, model in all_models.items():
                print(f"\n--- {name} ---")
                metrics, cm, y_pred, y_proba = evaluate_model(
                    model, processed['X_test'], processed['y_test'], name
                )
                all_metrics[name] = metrics
                model_performance[name] = _prediction_summary(processed['y_test'], y_pred, y_proba)

                raw_val = processed.get('X_val_full', processed.get('X_val_raw'))
                raw_test = processed.get('X_test_full', processed.get('X_test_raw'))
                extra_cols = ['hours-per-week'] if dataset_name == 'adult' else None
                model_paths = {}
                for split_name, X_split, y_split, X_raw in [
                    ('val', processed['X_val'], processed['y_val'], raw_val),
                    ('test', processed['X_test'], processed['y_test'], raw_test),
                ]:
                    try:
                        artifact_path = build_and_export_prediction_artifact(
                            dataset_name=dataset_name,
                            model_name=name,
                            split_name=split_name,
                            model=model,
                            X_split=X_split,
                            y_split=y_split,
                            X_raw_split=X_raw,
                            sensitive_attr_name=sensitive_attr,
                            extra_raw_columns=extra_cols,
                        )
                        model_paths[split_name] = artifact_path
                    except Exception as artifact_err:
                        print(
                            f"[Artifacts] Failed to export {dataset_name}/{name}/{split_name}: "
                            f"{artifact_err}"
                        )
                prediction_artifact_paths[name] = model_paths

            print("\n[6] Prediction artifacts exported for val/test.")

            print("\n[7] Fairness analysis on test...")
            fairness_results = {}
            sensitive_val = (
                processed['X_val_raw'][sensitive_attr].values
                if 'X_val_raw' in processed else None
            )
            if 'X_test_raw' in processed:
                sensitive_test = processed['X_test_raw'][sensitive_attr].values
            else:
                sensitive_test = processed['X_test']['sex'].values if 'sex' in processed['X_test'].columns else None

            for name, model in all_models.items():
                print(f"\n--- {name} fairness ---")
                y_pred = model.predict(processed['X_test'])
                fairness_metrics = calculate_all_fairness_metrics(
                    processed['y_test'], y_pred, sensitive_test
                )
                fairness_results[name] = fairness_metrics

            print("\n[8] Feature importance...")
            feature_importance_results = {}
            for name, model in all_models.items():
                if hasattr(model, 'feature_importances_') or hasattr(model, 'coef_'):
                    if 'LogisticRegression' in name:
                        model_type = 'lr'
                    elif 'RandomForest' in name or 'GradientBoosting' in name:
                        model_type = 'rf'
                    else:
                        model_type = 'rf'
                    importances = get_feature_importance(
                        model, processed['feature_names'], model_type=model_type
                    )
                    feature_importance_results[name] = importances
                    print(f"\n--- {name} Top 10 ---")
                    print(importances.head(10))

            print("\n[9] Counterfactual fairness check...")
            counterfactual_results = {}
            if 'LogisticRegression' in all_models:
                sensitive_feature = 'sex' if dataset_name == 'adult' else 'personal_status'
                X_test_data = processed['X_test']
                feature_names = processed.get('feature_names', None)
                from scipy import sparse
                if sparse.issparse(X_test_data):
                    X_test_dense = X_test_data.toarray()
                elif hasattr(X_test_data, 'toarray'):
                    X_test_dense = X_test_data.toarray()
                else:
                    X_test_dense = np.array(X_test_data)

                X_test_df = pd.DataFrame(X_test_dense, columns=feature_names)
                X_test_df.index = range(len(X_test_df))

                if 'X_test_raw' in processed and sensitive_feature in processed['X_test_raw'].columns:
                    target_groups = list(processed['X_test_raw'][sensitive_feature].unique())
                else:
                    target_groups = [0, 1]

                if len(target_groups) >= 2:
                    try:
                        cf_data, cf_mapping = generate_counterfactual_dataset(
                            X_test_df, feature_name=sensitive_feature, target_groups=target_groups
                        )
                        if not cf_data.empty:
                            meta_cols = ['original_index', 'original_value', 'counterfactual_value']
                            X_counterfactual = cf_data.drop(
                                [c for c in meta_cols if c in cf_data.columns], axis=1
                            )
                            if list(X_counterfactual.columns) != list(X_test_df.columns):
                                X_counterfactual = X_counterfactual.reindex(
                                    columns=X_test_df.columns, fill_value=0
                                )

                            original_indices = cf_data['original_index'].values
                            X_original_matched = X_test_dense[original_indices]
                            y_original_matched = processed['y_test'].values[original_indices]

                            cf_fairness = counterfactual_fairness_test(
                                all_models['LogisticRegression'],
                                X_original_matched,
                                X_counterfactual.values,
                                y_original_matched,
                                feature_name=sensitive_feature
                            )
                            counterfactual_results['LogisticRegression'] = cf_fairness
                            print_counterfactual_analysis(cf_fairness, sensitive_feature)
                    except Exception as cf_e:
                        print(f"Counterfactual analysis failed: {str(cf_e)}")

            print("\n[10] Fairness post-processing (tune on validation, report on test)...")
            improvement_results = {}

            if 'RandomForest' in all_models and sensitive_val is not None and sensitive_test is not None:
                rf_improvements = run_fairness_improvement(
                    'RandomForest',
                    all_models['RandomForest'],
                    processed['X_val'],
                    processed['y_val'],
                    sensitive_val,
                    processed['X_test'],
                    processed['y_test'],
                    sensitive_test
                )
                for key, value in rf_improvements.items():
                    improvement_results[key] = value

            federated_artifacts = {}
            federated_model = None
            round_based_models = {
                name: model
                for name, model in all_models.items()
                if name == 'RoundBasedFederatedGB' or name.startswith('RoundBasedFL')
            }
            if 'RoundBasedFederatedGB' in round_based_models:
                federated_model = round_based_models['RoundBasedFederatedGB']
            elif round_based_models:
                federated_model = next(iter(round_based_models.values()))
            elif 'FederatedStyleGB' in all_models:
                federated_model = all_models['FederatedStyleGB']

            if federated_model is not None:
                federated_artifacts = {
                    'client_metadata': getattr(federated_model, 'client_metadata', []),
                    'client_weights': getattr(federated_model, 'client_weights', {}),
                    'round_history': getattr(federated_model, 'round_history', []),
                    'round_histories': {
                        name: getattr(model, 'round_history', [])
                        for name, model in round_based_models.items()
                    },
                    'federated_summary': getattr(federated_model, 'federated_summary', {})
                }

            all_results[dataset_name] = {
                'metrics': all_metrics,
                'model_performance': model_performance,
                'fairness': fairness_results,
                'feature_importance': feature_importance_results,
                'counterfactual': counterfactual_results,
                'improvement': improvement_results,
                'federated': federated_artifacts,
                'artifacts': {
                    'split_manifest': processed.get('split_manifest_path'),
                    'predictions': prediction_artifact_paths,
                },
            }
            print(f"\nDataset {dataset_name} analysis completed.")
            print("="*80)
        except Exception as e:
            print(f"\nDataset {dataset_name} analysis failed: {str(e)}")
            print("="*80)

    print("\n[10] Multi-dataset comparison...")
    if len(all_results) > 1:
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            print(f"\n--- {metric} comparison ---")
            for dataset, results in all_results.items():
                best_model = max(results['metrics'], key=lambda x: results['metrics'][x].get(metric, 0))
                best_value = results['metrics'][best_model].get(metric, 0)
                print(f"{dataset}: {best_model} = {best_value:.4f}")

        print("\n--- Fairness comparison ---")
        for dataset, results in all_results.items():
            best_fair_model = min(
                results['fairness'],
                key=lambda x: abs(results['fairness'][x].get('Demographic Parity (DP)', 1))
            )
            best_fair_value = results['fairness'][best_fair_model].get('Demographic Parity (DP)', 1)
            print(f"{dataset}: {best_fair_model} (DP diff: {best_fair_value:.4f})")

    return all_results


def plot_dataset_analysis(results):
    """
    涓烘瘡涓暟鎹泦缁樺埗鏈€閲嶈鐨勫浘琛?
    姣忎釜鏁版嵁闆嗕笉瓒呰繃涓ゅ紶缁樺浘
    """
    try:
        # 鍒涘缓缁撴灉鐩綍
        os.makedirs('results', exist_ok=True)
        os.makedirs('charts', exist_ok=True)
        
        print("寮€濮嬬敓鎴愬彲瑙嗗寲鍥捐〃...")
        
        # 1. 缁樺埗缁煎悎鎬ц兘鍜屽叕骞虫€у姣斿浘锛堟瘡涓暟鎹泦涓€寮狅級
        print("缁樺埗缁煎悎鎬ц兘鍜屽叕骞虫€у姣斿浘...")
        plot_combined_performance(results)
        
        # 2. 缁樺埗鍏钩鎬ф敼杩涘姣斿浘锛堟瘡涓暟鎹泦涓€寮狅級
        print("缁樺埗鍏钩鎬ф敼杩涘姣斿浘...")
        plot_combined_fairness_improvement(results)
        
        # 3. 缁樺埗澶氭暟鎹泦瀵规瘮鍥撅紙濡傛灉鏈夊涓暟鎹泦锛?
        if len(results) >= 2:
            print("缁樺埗澶氭暟鎹泦瀵规瘮鍥?..")
            plot_simple_dataset_comparison(results)
        
        print("All visualizations generated.")
    except Exception as e:
        print(f"鍙鍖栧垎鏋愯繃绋嬩腑鍑虹幇閿欒: {str(e)}")
        import traceback
        traceback.print_exc()


def plot_combined_performance(results):
    """
    缁樺埗缁煎悎鎬ц兘鍜屽叕骞虫€у姣斿浘
    鍚堝苟妯″瀷鎬ц兘鍜屽叕骞虫€ф寚鏍囧埌涓€涓浘琛ㄤ腑
    姣忎釜鏁版嵁闆嗕竴寮犲浘琛紝鍖呭惈鏈€閲嶈鐨勬寚鏍?
    """
    try:
        for dataset, data in results.items():
            try:
                # 妫€鏌ュ繀瑕佺殑鏁版嵁缁撴瀯
                if 'metrics' not in data or 'fairness' not in data:
                    print(f"{dataset} missing required metrics, skip plotting.")
                    continue
                
                # 鍑嗗鎬ц兘鏁版嵁
                performance_data = []
                for model, metrics in data['metrics'].items():
                    performance_data.append({
                        'model': model,
                        'accuracy': metrics.get('accuracy', 0),
                        'f1': metrics.get('f1', 0)
                    })
                
                # 鍑嗗鍏钩鎬ф暟鎹?
                fairness_data = []
                for model, metrics in data['fairness'].items():
                    fairness_data.append({
                        'model': model,
                        'demographic_parity': metrics.get('Demographic Parity (DP)', 0),
                        'disparate_impact': metrics.get('Disparate Impact Ratio (DIR)', 0)
                    })
                
                # 妫€鏌ユ暟鎹槸鍚︿负绌?
                if not performance_data or not fairness_data:
                    print(f"{dataset} does not have enough data for plotting.")
                    continue
                
                df_performance = pd.DataFrame(performance_data)
                df_fairness = pd.DataFrame(fairness_data)
                
                # 缁樺埗缁煎悎鍥捐〃 - 绠€鍖栦负2x2缃戞牸锛屽寘鍚渶閲嶈鐨勬寚鏍?
                fig, axes = plt.subplots(2, 2, figsize=(15, 10))
                axes = axes.flatten()
                
                # 浣跨敤涓嶅悓鐨勮皟鑹叉澘
                palettes = ['Blues', 'Greens', 'Reds', 'Purples']
                
                # 1. 缁樺埗鍑嗙‘鐜囷紙鏈€閲嶈鐨勬€ц兘鎸囨爣锛?
                sns.barplot(x='model', y='accuracy', data=df_performance, ax=axes[0], palette='Blues_d')
                axes[0].set_title(f'{dataset} - Model Accuracy', fontsize=12, fontweight='bold')
                axes[0].set_xlabel('Model', fontsize=10)
                axes[0].set_ylabel('Accuracy', fontsize=10)
                axes[0].set_ylim(0, 1)
                axes[0].tick_params(axis='x', rotation=45, labelsize=9)
                axes[0].tick_params(axis='y', labelsize=9)
                
                # 2. 缁樺埗F1鍒嗘暟锛堥噸瑕佺殑缁煎悎鎬ц兘鎸囨爣锛?
                sns.barplot(x='model', y='f1', data=df_performance, ax=axes[1], palette='Greens_d')
                axes[1].set_title(f'{dataset} - Model F1 Score', fontsize=12, fontweight='bold')
                axes[1].set_xlabel('Model', fontsize=10)
                axes[1].set_ylabel('F1 Score', fontsize=10)
                axes[1].set_ylim(0, 1)
                axes[1].tick_params(axis='x', rotation=45, labelsize=9)
                axes[1].tick_params(axis='y', labelsize=9)
                
                # 3. 缁樺埗浜哄彛缁熻骞充环宸紓锛堟渶閲嶈鐨勫叕骞虫€ф寚鏍囷級
                sns.barplot(x='model', y='demographic_parity', data=df_fairness, ax=axes[2], palette='Reds_d')
                axes[2].set_title(f'{dataset} - Demographic Parity', fontsize=12, fontweight='bold')
                axes[2].set_xlabel('Model', fontsize=10)
                axes[2].set_ylabel('DP Difference', fontsize=10)
                axes[2].set_ylim(0, 1)
                axes[2].tick_params(axis='x', rotation=45, labelsize=9)
                axes[2].tick_params(axis='y', labelsize=9)
                
                # 4. 缁樺埗涓嶅悓褰卞搷姣旂巼锛堥噸瑕佺殑鍏钩鎬ф寚鏍囷級
                sns.barplot(x='model', y='disparate_impact', data=df_fairness, ax=axes[3], palette='Purples_d')
                axes[3].set_title(f'{dataset} - Disparate Impact', fontsize=12, fontweight='bold')
                axes[3].set_xlabel('Model', fontsize=10)
                axes[3].set_ylabel('DIR', fontsize=10)
                axes[3].axhline(y=0.8, color='r', linestyle='--', label='0.8 threshold')
                axes[3].legend(fontsize=9)
                axes[3].tick_params(axis='x', rotation=45, labelsize=9)
                axes[3].tick_params(axis='y', labelsize=9)
                
                plt.tight_layout()
                plt.savefig(f'charts/{dataset}_performance_fairness.png', dpi=300, bbox_inches='tight')
                print(f"{dataset} performance/fairness chart saved.")
                plt.close(fig)  # 鍏抽棴鍥捐〃浠ラ噴鏀惧唴瀛?
            except Exception as e:
                print(f"缁樺埗{dataset}鏁版嵁闆嗘€ц兘鍥炬椂鍑洪敊: {str(e)}")
                plt.close('all')  # 鍏抽棴鎵€鏈夊浘琛ㄤ互閲婃斁鍐呭瓨
                continue
    except Exception as e:
        print(f"plot_combined_performance鍑芥暟鍑洪敊: {str(e)}")
        import traceback
        traceback.print_exc()


def _legacy_plot_combined_fairness_improvement(results):
    """
    缁樺埗缁煎悎鍏钩鎬ф敼杩涘姣斿浘
    鍚堝苟涓嶅悓鏀硅繘鏂规硶鐨勬晥鏋滃埌涓€涓浘琛ㄤ腑
    姣忎釜鏁版嵁闆嗕竴寮犲浘琛紝鍖呭惈鏈€閲嶈鐨勫叕骞虫€ф敼杩涙寚鏍?
    """
    try:
        for dataset, data in results.items():
            try:
                # 妫€鏌ュ繀瑕佺殑鏁版嵁缁撴瀯
                if 'improvement' not in data or not data['improvement']:
                    print(f"{dataset} 鏁版嵁闆嗘病鏈夊叕骞虫€ф敼杩涙暟鎹紝璺宠繃缁樺浘")
                    continue
                
                improvement = data['improvement']
                
                # 鍑嗗鏁版嵁
                improvement_data = []
                
                # 娣诲姞鍘熷妯″瀷
                if 'threshold_optimization' in improvement:
                    opt_data = improvement['threshold_optimization']
                    # 妫€鏌ュ繀瑕佺殑鏁版嵁缁撴瀯
                    if 'metrics' in opt_data and 'fairness_before' in opt_data and 'fairness_after' in opt_data:
                        improvement_data.append({
                            'method': '鍘熷妯″瀷',
                            'accuracy': opt_data['metrics'].get('accuracy', 0),
                            'demographic_parity': opt_data['fairness_before'].get('Demographic Parity (DP)', 0),
                            'disparate_impact': opt_data['fairness_before'].get('Disparate Impact Ratio (DIR)', 0)
                        })
                        
                        # 娣诲姞闃堝€间紭鍖?
                        improvement_data.append({
                            'method': 'threshold_optimization',
                            'accuracy': opt_data['metrics'].get('accuracy', 0),
                            'demographic_parity': opt_data['fairness_after'].get('Demographic Parity (DP)', 0),
                            'disparate_impact': opt_data['fairness_after'].get('Disparate Impact Ratio (DIR)', 0)
                        })
                
                # 娣诲姞鎷掔粷閫夐」鍒嗙被
                if 'reject_option_classification' in improvement:
                    roc_data = improvement['reject_option_classification']
                    # 妫€鏌ュ繀瑕佺殑鏁版嵁缁撴瀯
                    if 'fairness_after' in roc_data:
                        improvement_data.append({
                            'method': '鎷掔粷閫夐」鍒嗙被',
                            'accuracy': 0,  # ROC鏂规硶娌℃湁鐩存帴鐨勫噯纭巼鎸囨爣
                            'demographic_parity': roc_data['fairness_after'].get('Demographic Parity (DP)', 0),
                            'disparate_impact': roc_data['fairness_after'].get('Disparate Impact Ratio (DIR)', 0)
                        })
                
                # 妫€鏌ユ暟鎹槸鍚︿负绌?
                if not improvement_data:
                    print(f"{dataset} does not have enough improvement data for plotting.")
                    continue
                
                df_improvement = pd.DataFrame(improvement_data)
                
                # 缁樺埗鏀硅繘瀵规瘮鍥?- 绠€鍖栦负2x2缃戞牸锛屽寘鍚渶閲嶈鐨勬寚鏍?
                fig, axes = plt.subplots(2, 2, figsize=(15, 10))
                axes = axes.flatten()
                
                # 1. 缁樺埗鍑嗙‘鐜囧姣旓紙鏈€閲嶈鐨勬€ц兘鎸囨爣锛?
                if 'accuracy' in df_improvement.columns:
                    sns.barplot(x='method', y='accuracy', data=df_improvement, ax=axes[0], palette='Oranges_d')
                    axes[0].set_title(f'{dataset} - Accuracy Improvement', fontsize=12, fontweight='bold')
                    axes[0].set_xlabel('Method', fontsize=10)
                    axes[0].set_ylabel('Accuracy', fontsize=10)
                    axes[0].set_ylim(0, 1)
                    axes[0].tick_params(axis='x', labelsize=9)
                    axes[0].tick_params(axis='y', labelsize=9)
                
                # 2. 缁樺埗浜哄彛缁熻骞充环宸紓鏀硅繘锛堟渶閲嶈鐨勫叕骞虫€ф寚鏍囷級
                sns.barplot(x='method', y='demographic_parity', data=df_improvement, ax=axes[1], palette='Blues_d')
                axes[1].set_title(f'{dataset} - DP Improvement', fontsize=12, fontweight='bold')
                axes[1].set_xlabel('Method', fontsize=10)
                axes[1].set_ylabel('DP Difference', fontsize=10)
                axes[1].set_ylim(0, 1)
                axes[1].tick_params(axis='x', labelsize=9)
                axes[1].tick_params(axis='y', labelsize=9)
                
                # 3. 缁樺埗涓嶅悓褰卞搷姣旂巼鏀硅繘锛堥噸瑕佺殑鍏钩鎬ф寚鏍囷級
                sns.barplot(x='method', y='disparate_impact', data=df_improvement, ax=axes[2], palette='Greens_d')
                axes[2].set_title(f'{dataset} - DIR Improvement', fontsize=12, fontweight='bold')
                axes[2].set_xlabel('Method', fontsize=10)
                axes[2].set_ylabel('DIR', fontsize=10)
                axes[2].axhline(y=0.8, color='r', linestyle='--', label='0.8 threshold')
                axes[2].legend(fontsize=9)
                axes[2].tick_params(axis='x', labelsize=9)
                axes[2].tick_params(axis='y', labelsize=9)
                
                # 4. 绉婚櫎鏈€鍚庝竴涓瓙鍥撅紙淇濇寔鏁存磥锛?
                fig.delaxes(axes[3])
                
                plt.tight_layout()
                plt.savefig(f'charts/{dataset}_fairness_improvement.png', dpi=300, bbox_inches='tight')
                print(f"{dataset} fairness-improvement chart saved.")
                plt.close(fig)  # 鍏抽棴鍥捐〃浠ラ噴鏀惧唴瀛?
            except Exception as e:
                print(f"缁樺埗{dataset}鏁版嵁闆嗗叕骞虫€ф敼杩涘浘鏃跺嚭閿? {str(e)}")
                plt.close('all')  # 鍏抽棴鎵€鏈夊浘琛ㄤ互閲婃斁鍐呭瓨
                continue
    except Exception as e:
        print(f"plot_combined_fairness_improvement鍑芥暟鍑洪敊: {str(e)}")
        import traceback
        traceback.print_exc()


def plot_simple_dataset_comparison(results):
    """
    缁樺埗绠€鍖栫殑澶氭暟鎹泦瀵规瘮鍥?
    """
    try:
        # 妫€鏌ユ暟鎹泦鏁伴噺
        if len(results) < 2:
            print("Not enough datasets for cross-dataset comparison plot.")
            return
        
        # 鍑嗗鏁版嵁
        comparison_data = []
        for dataset, data in results.items():
            try:
                # 妫€鏌ュ繀瑕佺殑鏁版嵁缁撴瀯
                if 'metrics' not in data or 'fairness' not in data:
                    print(f"{dataset} missing required metrics, skip dataset comparison.")
                    continue
                
                # 鎵惧埌姣忎釜鏁版嵁闆嗙殑鏈€浣虫ā鍨嬶紙鎸夊噯纭巼锛?
                if not data['metrics']:
                    print(f"{dataset} 鏁版嵁闆嗘病鏈夋ā鍨嬫寚鏍囷紝璺宠繃瀵规瘮")
                    continue
                
                best_model = max(data['metrics'], key=lambda x: data['metrics'][x].get('accuracy', 0))
                best_metrics = data['metrics'][best_model]
                best_fairness = data['fairness'][best_model]
                
                comparison_data.append({
                    'dataset': dataset,
                    'best_model': best_model,
                    'accuracy': best_metrics.get('accuracy', 0),
                    'demographic_parity': best_fairness.get('Demographic Parity (DP)', 0),
                    'disparate_impact': best_fairness.get('Disparate Impact Ratio (DIR)', 0)
                })
            except Exception as e:
                print(f"澶勭悊{dataset}鏁版嵁闆嗘椂鍑洪敊: {str(e)}")
                continue
        
        # 妫€鏌ユ暟鎹槸鍚︿负绌?
        if len(comparison_data) < 2:
            print("Not enough valid datasets for comparison plotting.")
            return
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # 缁樺埗绠€鍖栫殑瀵规瘮鍥?
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        # 缁樺埗鍑嗙‘鐜囧姣?
        sns.barplot(x='dataset', y='accuracy', data=df_comparison, ax=axes[0], palette='Purples_d')
        axes[0].set_title('Dataset Accuracy Comparison', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Dataset', fontsize=10)
        axes[0].set_ylabel('Accuracy', fontsize=10)
        axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis='x', labelsize=9)
        axes[0].tick_params(axis='y', labelsize=9)
        
        # 缁樺埗鍏钩鎬ф寚鏍囧姣?
        sns.barplot(x='dataset', y='demographic_parity', data=df_comparison, ax=axes[1], palette='Blues_d')
        axes[1].set_title('Dataset Demographic Parity Comparison', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Dataset', fontsize=10)
        axes[1].set_ylabel('DP Difference', fontsize=10)
        axes[1].set_ylim(0, 1)
        axes[1].tick_params(axis='x', labelsize=9)
        axes[1].tick_params(axis='y', labelsize=9)
        
        sns.barplot(x='dataset', y='disparate_impact', data=df_comparison, ax=axes[2], palette='Greens_d')
        axes[2].set_title('Dataset Disparate Impact Comparison', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Dataset', fontsize=10)
        axes[2].set_ylabel('DIR', fontsize=10)
        axes[2].axhline(y=0.8, color='r', linestyle='--', label='0.8 threshold')
        axes[2].legend(fontsize=9)
        axes[2].tick_params(axis='x', labelsize=9)
        axes[2].tick_params(axis='y', labelsize=9)
        
        # 绉婚櫎鏈€鍚庝竴涓瓙鍥?
        fig.delaxes(axes[3])
        
        plt.tight_layout()
        plt.savefig('charts/dataset_comparison.png', dpi=300, bbox_inches='tight')
        print("澶氭暟鎹泦瀵规瘮鍥惧凡淇濆瓨鍒?charts/dataset_comparison.png")
        plt.close(fig)  # 鍏抽棴鍥捐〃浠ラ噴鏀惧唴瀛?
    except Exception as e:
        print(f"plot_simple_dataset_comparison鍑芥暟鍑洪敊: {str(e)}")
        plt.close('all')  # 鍏抽棴鎵€鏈夊浘琛ㄤ互閲婃斁鍐呭瓨
        import traceback
        traceback.print_exc()


def plot_combined_fairness_improvement(results):
    """
    Override: use test-set before/after metrics from post-processing outputs.
    """
    try:
        for dataset, data in results.items():
            improvement = data.get('improvement', {})
            if not improvement:
                print(f"{dataset} has no fairness-improvement data, skip.")
                continue

            improvement_data = []

            if 'threshold_optimization' in improvement:
                opt_data = improvement['threshold_optimization']
                perf_before = opt_data.get('performance_before', {})
                perf_after = opt_data.get('performance_after', {})
                fair_before = opt_data.get('fairness_before', {})
                fair_after = opt_data.get('fairness_after', {})

                improvement_data.append({
                    'method': 'baseline',
                    'accuracy': perf_before.get('accuracy', np.nan),
                    'demographic_parity': fair_before.get('Demographic Parity (DP)', np.nan),
                    'disparate_impact': fair_before.get('Disparate Impact Ratio (DIR)', np.nan)
                })
                improvement_data.append({
                    'method': 'threshold_optimization',
                    'accuracy': perf_after.get('accuracy', np.nan),
                    'demographic_parity': fair_after.get('Demographic Parity (DP)', np.nan),
                    'disparate_impact': fair_after.get('Disparate Impact Ratio (DIR)', np.nan)
                })

            if 'reject_option_classification' in improvement:
                roc_data = improvement['reject_option_classification']
                perf_after = roc_data.get('performance_after', {})
                fair_after = roc_data.get('fairness_after', {})
                improvement_data.append({
                    'method': 'reject_option_classification',
                    'accuracy': perf_after.get('accuracy', np.nan),
                    'demographic_parity': fair_after.get('Demographic Parity (DP)', np.nan),
                    'disparate_impact': fair_after.get('Disparate Impact Ratio (DIR)', np.nan)
                })

            if not improvement_data:
                continue

            df_improvement = pd.DataFrame(improvement_data)

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()

            sns.barplot(x='method', y='accuracy', data=df_improvement, ax=axes[0], palette='Oranges_d')
            axes[0].set_title(f'{dataset} - Accuracy (Test)')
            axes[0].set_ylim(0, 1)
            axes[0].tick_params(axis='x', labelsize=9)

            sns.barplot(x='method', y='demographic_parity', data=df_improvement, ax=axes[1], palette='Blues_d')
            axes[1].set_title(f'{dataset} - DP (Test)')
            axes[1].set_ylim(0, 1)
            axes[1].tick_params(axis='x', labelsize=9)

            sns.barplot(x='method', y='disparate_impact', data=df_improvement, ax=axes[2], palette='Greens_d')
            axes[2].set_title(f'{dataset} - DIR (Test)')
            axes[2].axhline(y=0.8, color='r', linestyle='--', label='0.8 threshold')
            axes[2].legend(fontsize=9)
            axes[2].tick_params(axis='x', labelsize=9)

            fig.delaxes(axes[3])
            plt.tight_layout()
            plt.savefig(f'charts/{dataset}_fairness_improvement.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
    except Exception as e:
        print(f"plot_combined_fairness_improvement failed: {str(e)}")


if __name__ == "__main__":
    print("Running experiment for german + adult datasets...")
    results = main(datasets=['german', 'adult'], random_state=42)

    if results:
        os.makedirs('results', exist_ok=True)
        os.makedirs('charts', exist_ok=True)

        adult_federated = results.get('adult', {}).get('federated', {})
        client_metadata = adult_federated.get('client_metadata', [])
        if client_metadata:
            export_client_metadata(client_metadata)
            print("Saved federated client metadata: results/adult_federated_clients.csv")

        round_histories = adult_federated.get('round_histories', {})
        round_history = adult_federated.get('round_history', [])
        if round_histories:
            export_federated_round_histories(round_histories)
            plot_federated_round_histories(round_histories)
            print("Saved federated round-history outputs:")
            print("  - results/adult_federated_round_history.csv")
            print("  - charts/federated_round_history.png")
        elif round_history:
            export_federated_round_history(round_history, model_name='RoundBasedFederatedGB')
            plot_federated_round_history(round_history, model_name='RoundBasedFederatedGB')
            print("Saved federated round-history outputs:")
            print("  - results/adult_federated_round_history.csv")
            print("  - charts/federated_round_history.png")

        federated_rows = build_federated_comparison_rows(results, dataset_name='adult')
        if federated_rows:
            export_federated_comparison(federated_rows)
            plot_federated_comparison(federated_rows)
            print("Saved federated comparison outputs:")
            print("  - results/adult_federated_vs_centralized.csv")
            print("  - charts/federated_vs_centralized.png")

        comparison_data = []
        for dataset, data in results.items():
            model_performance = data.get('model_performance', {})

            for model, fairness_metrics in data.get('fairness', {}).items():
                perf = model_performance.get(model, {})
                raw_metrics = data.get('metrics', {}).get(model, {})
                comparison_data.append({
                    'dataset': dataset,
                    'model': model,
                    'method': 'baseline',
                    'accuracy': perf.get('accuracy', raw_metrics.get('accuracy', np.nan)),
                    'precision': perf.get('precision', raw_metrics.get('precision', np.nan)),
                    'recall': perf.get('recall', raw_metrics.get('recall', np.nan)),
                    'f1': perf.get('f1', raw_metrics.get('f1', np.nan)),
                    'auc': perf.get('auc', raw_metrics.get('auc', np.nan)),
                    'tn': perf.get('tn', np.nan),
                    'fp': perf.get('fp', np.nan),
                    'fn': perf.get('fn', np.nan),
                    'tp': perf.get('tp', np.nan),
                    'demographic_parity_difference': fairness_metrics.get('Demographic Parity (DP)', np.nan),
                    'equal_opportunity_difference': fairness_metrics.get('Equal Opportunity (EO)', np.nan),
                    'disparate_impact_ratio': fairness_metrics.get('Disparate Impact Ratio (DIR)', np.nan),
                    'thresholds': ''
                })

            for method, improvement in data.get('improvement', {}).items():
                fairness_after = improvement.get('fairness_after', {})
                perf_after = improvement.get('performance_after', {})
                thresholds = improvement.get('thresholds', '')
                comparison_data.append({
                    'dataset': dataset,
                    'model': improvement.get('model', 'RandomForest'),
                    'method': method,
                    'accuracy': perf_after.get('accuracy', np.nan),
                    'precision': perf_after.get('precision', np.nan),
                    'recall': perf_after.get('recall', np.nan),
                    'f1': perf_after.get('f1', np.nan),
                    'auc': perf_after.get('auc', np.nan),
                    'tn': perf_after.get('tn', np.nan),
                    'fp': perf_after.get('fp', np.nan),
                    'fn': perf_after.get('fn', np.nan),
                    'tp': perf_after.get('tp', np.nan),
                    'demographic_parity_difference': fairness_after.get('Demographic Parity (DP)', np.nan),
                    'equal_opportunity_difference': fairness_after.get('Equal Opportunity (EO)', np.nan),
                    'disparate_impact_ratio': fairness_after.get('Disparate Impact Ratio (DIR)', np.nan),
                    'thresholds': str(thresholds) if thresholds else ''
                })

        df_comparison = pd.DataFrame(comparison_data)
        df_comparison.to_csv('fairness_comparison.csv', index=False, encoding='utf-8-sig')
        print("\nResults saved to fairness_comparison.csv")

        print("\nGenerating visualizations...")
        plot_dataset_analysis(results)
        print("\nAll visualizations completed!")
    else:
        print("\nNo results generated.")
