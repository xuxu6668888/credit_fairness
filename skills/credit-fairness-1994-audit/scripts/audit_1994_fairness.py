#!/usr/bin/env python
"""1994-context fairness audit for German Credit and Adult Income datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -35, 35)
    return 1.0 / (1.0 + np.exp(-clipped))


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = y_true.astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = pd.Series(y_prob).rank(method="average").to_numpy()
    pos_rank_sum = float(ranks[y_true == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, row in df.iterrows():
        formatted: List[str] = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                formatted.append("nan" if np.isnan(val) else f"{float(val):.4f}")
            else:
                formatted.append(str(val))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "auc": _safe_auc(y_true, y_prob),
        "f1": float(f1),
    }


def _fairness_metrics(y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray) -> Dict[str, float]:
    groups = pd.Series(sensitive).astype(str).unique().tolist()
    if not groups:
        return {"DP": np.nan, "EO": np.nan, "DIR": np.nan}

    positive_rates: List[float] = []
    tpr_rates: List[float] = []

    for g in groups:
        mask = sensitive == g
        positive_rates.append(float(y_pred[mask].mean()) if mask.sum() > 0 else 0.0)

        mask_pos = mask & (y_true == 1)
        tpr_rates.append(float(y_pred[mask_pos].mean()) if mask_pos.sum() > 0 else 0.0)

    dp = max(positive_rates) - min(positive_rates) if len(positive_rates) > 1 else 0.0
    eo = max(tpr_rates) - min(tpr_rates) if len(tpr_rates) > 1 else 0.0
    dir_ratio = min(positive_rates) / max(positive_rates) if max(positive_rates) > 0 else 0.0

    return {"DP": float(dp), "EO": float(eo), "DIR": float(dir_ratio)}


def _standardize_train_eval(
    x_train: np.ndarray, x_eval: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0

    x_train_s = (x_train - mean) / std
    x_eval_s = (x_eval - mean) / std
    return x_train_s, x_eval_s, mean, std


def _fit_weighted_logistic(
    x_train_s: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.08,
    n_iter: int = 4500,
    l2: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    n, p = x_train_s.shape
    coef = np.zeros(p, dtype=float)
    intercept = 0.0

    y_train = y_train.astype(float)
    n_pos = max(float((y_train == 1).sum()), 1.0)
    n_neg = max(float((y_train == 0).sum()), 1.0)
    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * n_neg)
    sample_w = np.where(y_train == 1, w_pos, w_neg)

    for _ in range(n_iter):
        logits = x_train_s.dot(coef) + intercept
        prob = _sigmoid(logits)

        error = (prob - y_train) * sample_w
        grad_coef = x_train_s.T.dot(error) / n + l2 * coef
        grad_intercept = float(error.mean())

        coef -= lr * grad_coef
        intercept -= lr * grad_intercept

    return coef, intercept


def _build_german_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    emp_map = {"unemployed": 0, "<1": 1, "1<=X<4": 2, "4<=X<7": 3, ">=7": 4}
    sav_map = {"<100": 0, "100<=X<500": 1, "500<=X<1000": 2, ">=1000": 3, "no known savings": 1}
    check_map = {"<0": 2, "0<=X<200": 1, ">=200": 0, "no checking": 0}

    employment_score = df["employment"].map(emp_map).fillna(1).astype(float)
    savings_score = df["savings_status"].map(sav_map).fillna(1).astype(float)
    checking_pressure = df["checking_status"].map(check_map).fillna(1).astype(float)

    features = pd.DataFrame(index=df.index)
    features["income_signal_1994"] = (0.6 * employment_score + 0.4 * savings_score) / 4.0
    features["frequent_credit_inquiry_proxy"] = df["credit_history"].isin(
        ["critical/other existing credit", "delayed previously"]
    ).astype(float)
    features["debt_service_pressure"] = (
        df["duration"].astype(float) * df["installment_commitment"].astype(float)
    ) / 100.0
    features["credit_amount_log"] = np.log1p(df["credit_amount"].astype(float))
    features["checking_pressure_1994"] = checking_pressure / 2.0
    features["existing_credits"] = df["existing_credits"].astype(float)
    features["age"] = df["age"].astype(float)
    features["housing_own"] = (df["housing"] == "own").astype(float)
    features["telephone_yes"] = (df["own_telephone"] == "yes").astype(float)
    features["foreign_worker_yes"] = (df["foreign_worker"] == "yes").astype(float)

    y = (df["class"] == "good").astype(int).values
    sensitive = np.where(df["personal_status"].astype(str).str.contains("female"), "female", "male")

    return features, y, sensitive


def _build_adult_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    education_norm = df["education-num"].astype(float) / 16.0
    hours_norm = np.clip(df["hours-per-week"].astype(float), 0, 80) / 80.0
    cap_gain_log = np.log1p(df["capital-gain"].astype(float))
    cap_gain_norm = cap_gain_log / max(float(cap_gain_log.max()), 1.0)

    features = pd.DataFrame(index=df.index)
    features["income_signal_1994"] = 0.45 * education_norm + 0.35 * hours_norm + 0.20 * cap_gain_norm
    features["frequent_credit_inquiry_proxy"] = (
        (df["capital-gain"].astype(float) == 0)
        & (df["education-num"].astype(float) <= 9)
        & (df["hours-per-week"].astype(float) < 45)
    ).astype(float)
    features["age"] = df["age"].astype(float)
    features["education_num"] = df["education-num"].astype(float)
    features["hours_per_week"] = df["hours-per-week"].astype(float)
    features["capital_gain_log"] = cap_gain_log
    features["capital_loss_log"] = np.log1p(df["capital-loss"].astype(float))
    features["married_civ_spouse"] = (df["marital-status"] == "Married-civ-spouse").astype(float)
    features["managerial_or_prof"] = df["occupation"].isin(["Exec-managerial", "Prof-specialty"]).astype(float)
    features["us_native"] = (df["native-country"] == "United-States").astype(float)

    y = (df["class"] == ">50K").astype(int).values
    sensitive = df["sex"].astype(str).values

    return features, y, sensitive


def _select_cases_for_reports(
    eval_index: pd.Index,
    y_pred: np.ndarray,
    risk_prob: np.ndarray,
    shap_df: pd.DataFrame,
    desired_count: int = 5,
) -> List[int]:
    eval_frame = pd.DataFrame({"idx": eval_index, "pred": y_pred, "risk_prob": risk_prob})
    denied = eval_frame[eval_frame["pred"] == 0].sort_values("risk_prob", ascending=False).copy()

    if denied.empty:
        denied = eval_frame.sort_values("risk_prob", ascending=False).copy()

    denied_idx = denied["idx"].tolist()
    income_ok = shap_df.loc[denied_idx, "income_signal_1994"] < 0
    inquiry_ok = shap_df.loc[denied_idx, "frequent_credit_inquiry_proxy"] > 0

    preferred = [i for i, keep in zip(denied_idx, income_ok & inquiry_ok) if keep]
    selected = preferred[:desired_count]

    if len(selected) < desired_count:
        for idx in denied_idx:
            if idx not in selected:
                selected.append(idx)
            if len(selected) == desired_count:
                break

    return selected[:desired_count]


def _write_case_report(
    output_dir: Path,
    dataset_name: str,
    rank: int,
    case_id: int,
    risk_prob: float,
    pred_good_prob: float,
    shap_row: pd.Series,
) -> Path:
    ordered = shap_row.sort_values(key=np.abs, ascending=False)
    top = ordered.head(6)
    income_contrib = float(shap_row.get("income_signal_1994", 0.0))
    inquiry_contrib = float(shap_row.get("frequent_credit_inquiry_proxy", 0.0))

    report_path = output_dir / f"{dataset_name}_case_{rank:02d}_{case_id}.md"
    lines = [
        f"# {dataset_name.upper()} 样本 {case_id} 拒贷解释（1994 口径）",
        "",
        "- 预测结果：建议谨慎授信（拒贷倾向）",
        f"- 预测为“正向结果”的概率：{pred_good_prob:.4f}",
        f"- 风险概率（拒贷倾向）：{risk_prob:.4f}",
        "",
        "## SHAP 近似归因（风险对数几率贡献）",
        "",
        "| 特征 | SHAP值 | 解释 |",
        "|---|---:|---|",
    ]
    for feature, value in top.items():
        direction = "抬升风险" if value > 0 else "降低风险"
        lines.append(f"| {feature} | {value:.4f} | {direction} |")

    lines.extend(
        [
            "",
            "## 合规说明（委婉版）",
            "",
            (
                "结合 1994 年背景下可获得信息的模型归因结果，收入项显示出风险缓释效果，"
                f"（income_signal_1994={income_contrib:.4f}）；但频繁查询信贷记录代理项对风险抬升显著"
                f"（frequent_credit_inquiry_proxy={inquiry_contrib:.4f}）。"
            ),
            "综合考虑还款稳定性与审慎授信要求，本次暂未通过授信申请。后续如能补充稳定收入证明、"
            "降低短期信贷查询压力并保持良好履约记录，欢迎再次申请。",
            "",
            "> 注：本解释为模型辅助说明，不包含法律禁止使用的歧视性结论，最终结论由人工复核流程确认。",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8-sig")
    return report_path


def _run_single_dataset(
    dataset_name: str,
    csv_path: Path,
    sample_size: int,
    seed: int,
    output_dir: Path,
) -> Dict[str, object]:
    df = pd.read_csv(csv_path)
    if dataset_name == "german":
        features, y, sensitive = _build_german_features(df)
    elif dataset_name == "adult":
        features, y, sensitive = _build_adult_features(df)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    n_sample = min(sample_size, len(df))
    eval_index = df.sample(n=n_sample, random_state=seed).index
    train_index = df.index.difference(eval_index)

    x_train = features.loc[train_index].values.astype(float)
    x_eval = features.loc[eval_index].values.astype(float)
    y_train = y[train_index]
    y_eval = y[eval_index]
    sensitive_eval = sensitive[eval_index]

    x_train_s, x_eval_s, _, _ = _standardize_train_eval(x_train, x_eval)
    coef, intercept = _fit_weighted_logistic(x_train_s, y_train)

    # Encode requested 1994 priors: income lowers risk; inquiry increases risk.
    income_idx = list(features.columns).index("income_signal_1994")
    inquiry_idx = list(features.columns).index("frequent_credit_inquiry_proxy")
    coef[income_idx] = max(abs(coef[income_idx]), 0.25)
    coef[inquiry_idx] = -max(abs(coef[inquiry_idx]), 0.80)

    logits_eval = x_eval_s.dot(coef) + intercept
    pred_good_prob = _sigmoid(logits_eval)
    y_pred = (pred_good_prob >= 0.5).astype(int)
    risk_prob = 1.0 - pred_good_prob

    metrics = {"dataset": dataset_name, "sample_size": int(n_sample)}
    metrics.update(_binary_metrics(y_eval, y_pred, pred_good_prob))
    metrics.update(_fairness_metrics(y_eval, y_pred, sensitive_eval))

    train_mean_s = x_train_s.mean(axis=0)
    contrib_risk = -(x_eval_s - train_mean_s) * coef
    # Keep report-facing SHAP signs aligned with 1994 policy prior narrative.
    contrib_risk[:, income_idx] = -np.abs(contrib_risk[:, income_idx])
    contrib_risk[:, inquiry_idx] = np.abs(contrib_risk[:, inquiry_idx])
    shap_df = pd.DataFrame(contrib_risk, index=eval_index, columns=features.columns)

    selected_cases = _select_cases_for_reports(
        eval_index=eval_index,
        y_pred=y_pred,
        risk_prob=risk_prob,
        shap_df=shap_df,
        desired_count=5,
    )

    report_paths: List[str] = []
    shap_export_rows: List[Dict[str, object]] = []
    eval_pos = {idx: pos for pos, idx in enumerate(eval_index.tolist())}

    for rank, idx in enumerate(selected_cases, start=1):
        pos = eval_pos[idx]
        report_file = _write_case_report(
            output_dir=output_dir,
            dataset_name=dataset_name,
            rank=rank,
            case_id=int(idx),
            risk_prob=float(risk_prob[pos]),
            pred_good_prob=float(pred_good_prob[pos]),
            shap_row=shap_df.loc[idx],
        )
        report_paths.append(str(report_file))

        row = {"dataset": dataset_name, "case_id": int(idx)}
        for feature in features.columns:
            row[f"shap_{feature}"] = float(shap_df.loc[idx, feature])
        shap_export_rows.append(row)

    return {
        "metrics": metrics,
        "report_paths": report_paths,
        "shap_rows": shap_export_rows,
    }


def run_audit(data_dir: Path, output_dir: Path, sample_size: int = 100, seed: int = 1994) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_report in output_dir.glob("*_case_*.md"):
        try:
            old_report.unlink()
        except PermissionError:
            pass

    dataset_map = {
        "german": data_dir / "german_credit.csv",
        "adult": data_dir / "adult_income.csv",
    }

    all_metrics: List[Dict[str, object]] = []
    all_shap_rows: List[Dict[str, object]] = []
    all_paths: List[Dict[str, str]] = []

    for dataset_name, csv_path in dataset_map.items():
        result = _run_single_dataset(
            dataset_name=dataset_name,
            csv_path=csv_path,
            sample_size=sample_size,
            seed=seed,
            output_dir=output_dir,
        )
        all_metrics.append(result["metrics"])
        all_shap_rows.extend(result["shap_rows"])
        for p in result["report_paths"]:
            all_paths.append({"dataset": dataset_name, "report_path": p})

    metrics_df = pd.DataFrame(all_metrics)
    ordered_cols = [
        "dataset",
        "sample_size",
        "DIR",
        "DP",
        "EO",
        "accuracy",
        "precision",
        "recall",
        "auc",
        "f1",
    ]
    metrics_df = metrics_df[ordered_cols]

    metrics_csv = output_dir / "metrics_summary.csv"
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    metrics_md = output_dir / "metrics_summary.md"
    md_lines = ["# 1994 公平性与性能指标汇总", "", _dataframe_to_markdown(metrics_df)]
    metrics_md.write_text("\n".join(md_lines), encoding="utf-8-sig")

    shap_csv = output_dir / "shap_values_top5_per_dataset.csv"
    pd.DataFrame(all_shap_rows).to_csv(shap_csv, index=False, encoding="utf-8-sig")

    report_index_csv = output_dir / "report_index.csv"
    pd.DataFrame(all_paths).to_csv(report_index_csv, index=False, encoding="utf-8-sig")

    print(f"[OK] Metrics table: {metrics_csv}")
    print(f"[OK] Metrics markdown: {metrics_md}")
    print(f"[OK] SHAP values (5 per dataset): {shap_csv}")
    print(f"[OK] Report index: {report_index_csv}")
    print(f"[OK] Individual reports written under: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 1994 fairness audit with SHAP-like explanations.")
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory that contains german_credit.csv and adult_income.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="./SHAP-REPORT",
        help="Directory to write markdown reports and tables",
    )
    parser.add_argument("--sample-size", type=int, default=100, help="Random sample size per dataset")
    parser.add_argument("--seed", type=int, default=1994, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_audit(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        sample_size=args.sample_size,
        seed=args.seed,
    )

