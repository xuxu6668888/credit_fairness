#!/usr/bin/env python3
"""Build a compact fairness audit bundle from saved experiment artifacts."""

from __future__ import annotations

import argparse
import math
import re
from datetime import datetime
from pathlib import Path

import pandas as pd


REQUIRED_PREDICTION_COLUMNS = {
    "dataset",
    "model",
    "split",
    "row_id",
    "y_true",
    "y_pred",
    "y_proba",
    "sensitive_attr",
}
REQUIRED_MANIFEST_COLUMNS = {"dataset", "row_id", "split"}
BASE_CASE_COLUMNS = [
    "dataset",
    "model",
    "split",
    "row_id",
    "y_true",
    "y_pred",
    "y_proba",
    "sensitive_attr",
]
METRIC_ALIASES = {
    "accuracy": ["accuracy"],
    "precision": ["precision"],
    "recall": ["recall"],
    "f1": ["f1"],
    "auc": ["auc"],
    "dp": ["dp", "demographic_parity_difference", "demographic parity (dp)"],
    "eo": ["eo", "equal_opportunity_difference", "equal opportunity (eo)"],
    "dir": ["dir", "disparate_impact_ratio", "disparate impact ratio (dir)"],
}
MODEL_ALIASES = {
    "gradientboosting": {"gradientboosting", "centralizedgb"},
    "centralizedgb": {"centralizedgb", "gradientboosting"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset name, such as adult or german")
    parser.add_argument("--model", required=True, help="Model artifact folder name")
    parser.add_argument(
        "--artifacts-root",
        default="results/artifacts",
        help="Root directory containing split manifests and prediction artifacts",
    )
    parser.add_argument("--manifest", help="Optional explicit split manifest path")
    parser.add_argument("--val-predictions", help="Optional explicit validation prediction path")
    parser.add_argument("--test-predictions", help="Optional explicit test prediction path")
    parser.add_argument("--summary-csv", help="Optional comparison or metrics summary CSV")
    parser.add_argument("--baseline-model", help="Optional baseline model folder name for comparison")
    parser.add_argument("--baseline-val-predictions", help="Optional explicit baseline validation path")
    parser.add_argument("--baseline-test-predictions", help="Optional explicit baseline test path")
    parser.add_argument("--output-dir", help="Directory for markdown/csv outputs; defaults to results/audit_bundle/{dataset}/{model}")
    parser.add_argument("--case-count", type=int, default=5, help="Number of representative validation cases")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for boundary analysis")
    return parser.parse_args()


def normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def derive_prediction_path(artifacts_root: Path, dataset: str, model: str, split: str) -> Path:
    return artifacts_root / dataset / model / f"{split}_predictions.csv"


def model_keys(model: str) -> set[str]:
    key = normalize_name(model)
    return MODEL_ALIASES.get(key, {key})


def default_output_dir(dataset: str, model: str) -> Path:
    return Path("results") / "audit_bundle" / dataset / model


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def ensure_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def align_types(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["row_id"] = result["row_id"].astype(str)
    result["y_true"] = result["y_true"].astype(int)
    result["y_pred"] = result["y_pred"].astype(int)
    result["y_proba"] = result["y_proba"].astype(float)
    result["sensitive_attr"] = result["sensitive_attr"].astype(str)
    return result


def validate_split(
    frame: pd.DataFrame,
    manifest: pd.DataFrame,
    dataset: str,
    expected_split: str,
    label: str,
) -> list[str]:
    warnings: list[str] = []
    split_values = set(frame["split"].astype(str).str.lower().unique())
    if split_values != {expected_split}:
        warnings.append(
            f"{label} contains split values {sorted(split_values)} instead of only '{expected_split}'."
        )

    manifest_rows = manifest.copy()
    manifest_rows["row_id"] = manifest_rows["row_id"].astype(str)
    manifest_rows["dataset"] = manifest_rows["dataset"].astype(str)
    manifest_rows["split"] = manifest_rows["split"].astype(str).str.lower()
    manifest_rows = manifest_rows[manifest_rows["dataset"].map(normalize_name) == normalize_name(dataset)]

    joined = frame[["row_id"]].drop_duplicates().merge(
        manifest_rows[["row_id", "split"]],
        on="row_id",
        how="left",
    )
    missing = int(joined["split"].isna().sum())
    mismatched = int(joined["split"].notna().sum() - (joined["split"] == expected_split).sum())
    if missing:
        warnings.append(f"{label} has {missing} row_id values missing from the split manifest.")
    if mismatched:
        warnings.append(f"{label} has {mismatched} row_id values assigned to another split in the manifest.")
    return warnings


def safe_auc(y_true: pd.Series, y_proba: pd.Series) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    data = pd.DataFrame({"y_true": y_true.astype(int), "y_proba": y_proba.astype(float)})
    positive_count = int((data["y_true"] == 1).sum())
    negative_count = int((data["y_true"] == 0).sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    ranks = data["y_proba"].rank(method="average")
    positive_rank_sum = float(ranks[data["y_true"] == 1].sum())
    auc = (positive_rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)
    return float(auc)


def compute_group_rates(frame: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    positive_rates = frame.groupby("sensitive_attr")["y_pred"].mean().to_dict()
    tprs: dict[str, float] = {}
    for group, group_frame in frame.groupby("sensitive_attr"):
        positives = group_frame[group_frame["y_true"] == 1]
        if not positives.empty:
            tprs[group] = float(positives["y_pred"].mean())
    return positive_rates, tprs


def compute_metric_block(frame: pd.DataFrame) -> dict[str, object]:
    positive_rates, tprs = compute_group_rates(frame)
    y_true = frame["y_true"].astype(int)
    y_pred = frame["y_pred"].astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    total = len(frame)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    metrics = {
        "accuracy": float((tp + tn) / total) if total else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float((2 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0,
        "auc": safe_auc(frame["y_true"], frame["y_proba"]),
        "dp": float(max(positive_rates.values()) - min(positive_rates.values())) if positive_rates else float("nan"),
        "eo": float(max(tprs.values()) - min(tprs.values())) if len(tprs) >= 2 else float("nan"),
        "dir": float(min(positive_rates.values()) / max(positive_rates.values()))
        if positive_rates and max(positive_rates.values()) > 0
        else float("nan"),
    }
    return {
        "metrics": metrics,
        "positive_rates": positive_rates,
        "tprs": tprs,
    }


def format_metric(value: float | None) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float) and math.isnan(value):
        return "NA"
    return f"{float(value):.4f}"

def summarize_metric_table(title: str, metrics: dict[str, float]) -> str:
    rows = "\n".join(
        f"| {metric} | {format_metric(value)} |"
        for metric, value in [
            ("accuracy", metrics["accuracy"]),
            ("precision", metrics["precision"]),
            ("recall", metrics["recall"]),
            ("f1", metrics["f1"]),
            ("auc", metrics["auc"]),
            ("DP", metrics["dp"]),
            ("EO", metrics["eo"]),
            ("DIR", metrics["dir"]),
        ]
    )
    return f"## {title}\n\n| metric | value |\n| --- | --- |\n{rows}\n"


def group_table(title: str, values: dict[str, float], header_value: str) -> str:
    if not values:
        return f"## {title}\n\nNo group-level values available.\n"
    rows = "\n".join(f"| {group} | {format_metric(value)} |" for group, value in sorted(values.items()))
    return f"## {title}\n\n| sensitive_attr | {header_value} |\n| --- | --- |\n{rows}\n"


def load_summary_row(path: Path, dataset: str, model: str) -> pd.Series | None:
    summary = load_csv(path)
    if "dataset" not in summary.columns or "model" not in summary.columns:
        return None
    subset = summary[summary["dataset"].map(normalize_name) == normalize_name(dataset)]
    subset = subset[subset["model"].map(normalize_name).isin(model_keys(model))]
    if subset.empty:
        return None
    if "method" in subset.columns:
        baseline_rows = subset[subset["method"].astype(str).str.lower() == "baseline"]
        if not baseline_rows.empty:
            subset = baseline_rows
    return subset.iloc[0]


def summary_metric(row: pd.Series | None, canonical_name: str) -> float | None:
    if row is None:
        return None
    normalized = {normalize_name(column): column for column in row.index}
    for alias in METRIC_ALIASES[canonical_name]:
        alias_key = normalize_name(alias)
        if alias_key in normalized:
            value = row[normalized[alias_key]]
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def load_baseline_predictions(
    args: argparse.Namespace,
    artifacts_root: Path,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if not args.baseline_model and not args.baseline_val_predictions and not args.baseline_test_predictions:
        return None, None

    if args.baseline_val_predictions:
        baseline_val_path = Path(args.baseline_val_predictions)
    elif args.baseline_model:
        baseline_val_path = derive_prediction_path(artifacts_root, args.dataset, args.baseline_model, "val")
    else:
        baseline_val_path = None

    if args.baseline_test_predictions:
        baseline_test_path = Path(args.baseline_test_predictions)
    elif args.baseline_model:
        baseline_test_path = derive_prediction_path(artifacts_root, args.dataset, args.baseline_model, "test")
    else:
        baseline_test_path = None

    baseline_val = None
    baseline_test = None
    if baseline_val_path and baseline_val_path.exists():
        baseline_val = align_types(load_csv(baseline_val_path))
        ensure_columns(baseline_val, REQUIRED_PREDICTION_COLUMNS, "baseline validation predictions")
    if baseline_test_path and baseline_test_path.exists():
        baseline_test = align_types(load_csv(baseline_test_path))
        ensure_columns(baseline_test, REQUIRED_PREDICTION_COLUMNS, "baseline test predictions")
    return baseline_val, baseline_test


def prepare_case_frame(
    val_frame: pd.DataFrame,
    baseline_val: pd.DataFrame | None,
    baseline_name: str | None,
    threshold: float,
) -> pd.DataFrame:
    frame = val_frame.copy()
    frame["row_id"] = frame["row_id"].astype(str)
    frame["decision_margin"] = (frame["y_proba"] - threshold).abs()
    frame["error_strength"] = (frame["y_proba"] - frame["y_true"]).abs()

    if baseline_val is not None:
        compare = baseline_val[["row_id", "y_pred", "y_proba"]].copy()
        compare = compare.rename(columns={"y_pred": "baseline_y_pred", "y_proba": "baseline_y_proba"})
        frame = frame.merge(compare, on="row_id", how="left")
        frame["baseline_model"] = baseline_name or "baseline"
        frame["prediction_gap"] = (frame["y_proba"] - frame["baseline_y_proba"]).abs()
    else:
        frame["baseline_model"] = None
        frame["baseline_y_pred"] = pd.NA
        frame["baseline_y_proba"] = pd.NA
        frame["prediction_gap"] = pd.NA
    return frame


def representative_group_cases(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, group_frame in frame.groupby("sensitive_attr"):
        median_proba = group_frame["y_proba"].median()
        selected = group_frame.assign(group_distance=(group_frame["y_proba"] - median_proba).abs())
        selected = selected.sort_values(["group_distance", "row_id"], ascending=[True, True]).iloc[0]
        rows.append(selected)
    if not rows:
        return frame.iloc[0:0].copy()
    return pd.DataFrame(rows)


def candidate_pools(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    pools = [
        (
            "high_risk_rejection",
            frame[frame["y_pred"] == 0].sort_values(["y_proba", "row_id"], ascending=[True, True]),
        ),
        (
            "threshold_edge",
            frame.sort_values(["decision_margin", "row_id"], ascending=[True, True]),
        ),
        (
            "group_representative",
            representative_group_cases(frame).sort_values(["sensitive_attr", "row_id"], ascending=[True, True]),
        ),
        (
            "prediction_error",
            frame[frame["y_true"] != frame["y_pred"]].sort_values(["error_strength", "row_id"], ascending=[False, True]),
        ),
    ]
    baseline_pred = frame["baseline_y_pred"]
    baseline_compare = baseline_pred.where(baseline_pred.notna(), frame["y_pred"])
    disagreement_mask = baseline_pred.notna() & (frame["y_pred"] != baseline_compare)
    disagreement = frame[disagreement_mask]
    if not disagreement.empty:
        pools.append(
            (
                "model_disagreement",
                disagreement.sort_values(["prediction_gap", "row_id"], ascending=[False, True]),
            )
        )
    return pools


def select_cases(frame: pd.DataFrame, case_count: int) -> pd.DataFrame:
    pools = candidate_pools(frame)
    selected_ids: set[str] = set()
    rows: list[pd.Series] = []

    while len(rows) < case_count:
        progress = False
        for reason, pool in pools:
            for _, candidate in pool.iterrows():
                row_id = str(candidate["row_id"])
                if row_id in selected_ids:
                    continue
                selected = candidate.copy()
                selected["selection_reason"] = reason
                rows.append(selected)
                selected_ids.add(row_id)
                progress = True
                break
            if len(rows) >= case_count:
                break
        if not progress:
            break

    if len(rows) < case_count:
        fallback = frame.sort_values(["decision_margin", "error_strength", "row_id"], ascending=[True, False, True])
        for _, candidate in fallback.iterrows():
            row_id = str(candidate["row_id"])
            if row_id in selected_ids:
                continue
            selected = candidate.copy()
            selected["selection_reason"] = "additional_validation_case"
            rows.append(selected)
            selected_ids.add(row_id)
            if len(rows) >= case_count:
                break

    selected_frame = pd.DataFrame(rows).reset_index(drop=True)
    if selected_frame.empty:
        return selected_frame
    selected_frame.insert(0, "case_rank", range(1, len(selected_frame) + 1))
    return selected_frame


def extra_columns(frame: pd.DataFrame) -> list[str]:
    excluded = set(BASE_CASE_COLUMNS) | {
        "decision_margin",
        "error_strength",
        "baseline_model",
        "baseline_y_pred",
        "baseline_y_proba",
        "prediction_gap",
        "group_distance",
        "selection_reason",
        "case_rank",
    }
    return [column for column in frame.columns if column not in excluded][:6]


def case_reason_text(reason: str) -> str:
    mapping = {
        "high_risk_rejection": "Confident negative outcome on validation",
        "threshold_edge": "Near the decision threshold on validation",
        "group_representative": "Representative validation case for a sensitive group",
        "prediction_error": "Validation prediction error worth discussing",
        "model_disagreement": "Validation case with meaningful model disagreement",
        "additional_validation_case": "Additional validation case to complete the bundle",
    }
    return mapping.get(reason, reason.replace("_", " "))


def build_case_narrative(case_row: pd.Series, threshold: float) -> list[str]:
    notes = [case_reason_text(str(case_row["selection_reason"]))]
    if case_row["y_pred"] != case_row["y_true"]:
        notes.append("The prediction is wrong on validation, so it is useful for error analysis rather than final claims.")
    if abs(float(case_row["y_proba"]) - threshold) <= 0.05:
        notes.append("The score sits close to the threshold, which makes it useful for explaining decision sensitivity.")
    if pd.notna(case_row.get("baseline_y_pred")) and case_row["y_pred"] != case_row["baseline_y_pred"]:
        notes.append(
            f"The target model and {case_row['baseline_model']} disagree on this row, which helps explain the trade-off story."
        )
    notes.append("Use this case as a validation-side illustration, not as a locked test result.")
    return notes


def write_case_markdown(path: Path, case_row: pd.Series, extra_fields: list[str], threshold: float) -> None:
    lines = [
        f"# Case {int(case_row['case_rank']):02d}",
        "",
        "## Selection",
        "",
        f"- Reason: {case_reason_text(str(case_row['selection_reason']))}",
        f"- Split: {case_row['split']}",
        f"- Row ID: {case_row['row_id']}",
        "",
        "## Prediction Snapshot",
        "",
        "| field | value |",
        "| --- | --- |",
        f"| dataset | {case_row['dataset']} |",
        f"| model | {case_row['model']} |",
        f"| y_true | {case_row['y_true']} |",
        f"| y_pred | {case_row['y_pred']} |",
        f"| y_proba | {format_metric(float(case_row['y_proba']))} |",
        f"| sensitive_attr | {case_row['sensitive_attr']} |",
    ]

    if pd.notna(case_row.get("baseline_y_pred")):
        lines.extend(
            [
                f"| baseline_model | {case_row['baseline_model']} |",
                f"| baseline_y_pred | {case_row['baseline_y_pred']} |",
                f"| baseline_y_proba | {format_metric(float(case_row['baseline_y_proba']))} |",
            ]
        )

    if extra_fields:
        lines.extend(["", "## Context Fields", "", "| field | value |", "| --- | --- |"])
        for field in extra_fields:
            lines.append(f"| {field} | {case_row[field]} |")

    lines.extend(["", "## Narrative Notes", ""])
    for note in build_case_narrative(case_row, threshold):
        lines.append(f"- {note}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def tradeoff_sentence(metric_name: str, target_value: float | None, baseline_value: float | None) -> str | None:
    if target_value is None or baseline_value is None:
        return None
    delta = target_value - baseline_value
    if metric_name in {"dp", "eo"}:
        direction = "lower" if delta < 0 else "higher"
        return f"{metric_name.upper()} is {abs(delta):.4f} {direction} than the comparison model."
    if metric_name == "dir":
        target_gap = abs(1.0 - target_value)
        baseline_gap = abs(1.0 - baseline_value)
        if math.isnan(target_gap) or math.isnan(baseline_gap):
            return None
        better = "closer to 1.0" if target_gap < baseline_gap else "farther from 1.0"
        return f"DIR is {better} by {abs(target_gap - baseline_gap):.4f}."
    direction = "higher" if delta > 0 else "lower"
    return f"{metric_name.upper()} is {abs(delta):.4f} {direction} than the comparison model."


def fairness_observations(metrics: dict[str, float]) -> list[str]:
    notes = []
    if not math.isnan(metrics["dir"]) and metrics["dir"] < 0.8:
        notes.append(f"DIR={metrics['dir']:.4f} remains below 0.8, so selection-rate imbalance is still visible.")
    if not math.isnan(metrics["dp"]) and metrics["dp"] > 0.1:
        notes.append(f"DP={metrics['dp']:.4f} indicates a noticeable gap in positive prediction rates.")
    if not math.isnan(metrics["eo"]) and metrics["eo"] > 0.1:
        notes.append(f"EO={metrics['eo']:.4f} suggests true-positive rates still differ across groups.")
    if not notes:
        notes.append("No single fairness metric removes the need for case-level review; keep the interpretation descriptive.")
    return notes

def write_tradeoff_notes(
    path: Path,
    dataset: str,
    model: str,
    baseline_label: str | None,
    comparison_metrics: dict[str, float] | None,
    test_metrics: dict[str, float],
    summary_source: str | None,
) -> None:
    lines = [
        "# Performance-Fairness Trade-off Notes",
        "",
        "Validation artifacts drive the explanation and case narrative. Test metrics are the locked final results cited in the conclusion.",
        "",
        f"- Dataset: {dataset}",
        f"- Target model: {model}",
    ]
    if baseline_label:
        lines.append(f"- Comparison model: {baseline_label}")
    if summary_source:
        lines.append(f"- Comparison source: {summary_source}")

    lines.extend(["", "## Notes", ""])
    lines.append(
        f"1. Locked test metrics for {model}: accuracy {format_metric(test_metrics['accuracy'])}, precision {format_metric(test_metrics['precision'])}, recall {format_metric(test_metrics['recall'])}, f1 {format_metric(test_metrics['f1'])}, auc {format_metric(test_metrics['auc'])}."
    )
    lines.append(
        f"2. Locked test fairness metrics: DP {format_metric(test_metrics['dp'])}, EO {format_metric(test_metrics['eo'])}, DIR {format_metric(test_metrics['dir'])}."
    )
    lines.append(
        "3. Validation-side narrative should focus on threshold behavior, subgroup patterns, and selected cases rather than on test anecdotes."
    )

    observation_line = " ".join(fairness_observations(test_metrics))
    lines.append(f"4. {observation_line}")

    if comparison_metrics and baseline_label:
        comparisons = []
        for metric_name in ["accuracy", "recall", "auc", "dp", "eo", "dir"]:
            sentence = tradeoff_sentence(metric_name, test_metrics.get(metric_name), comparison_metrics.get(metric_name))
            if sentence:
                comparisons.append(sentence)
        if comparisons:
            lines.append(f"5. Compared with {baseline_label}, " + " ".join(comparisons))
    else:
        lines.append("5. No comparison model metrics were available, so the trade-off note stays descriptive.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit_summary(
    path: Path,
    dataset: str,
    model: str,
    manifest_path: Path,
    val_path: Path,
    test_path: Path,
    summary_path: Path | None,
    val_block: dict[str, object],
    test_block: dict[str, object],
    selected_cases: pd.DataFrame,
    warnings: list[str],
) -> None:
    lines = [
        "# Audit Summary",
        "",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        f"- Dataset: {dataset}",
        f"- Model: {model}",
        "- Narrative source: validation artifacts",
        "- Locked citation source: test artifacts",
        "",
        "## Inputs",
        "",
        f"- Split manifest: {manifest_path.as_posix()}",
        f"- Validation predictions: {val_path.as_posix()}",
        f"- Test predictions: {test_path.as_posix()}",
    ]
    if summary_path:
        lines.append(f"- Summary table: {summary_path.as_posix()}")

    lines.extend(
        [
            "",
            summarize_metric_table("Validation Interpretation Metrics", val_block["metrics"]),
            group_table("Validation Group Positive Rates", val_block["positive_rates"], "positive_rate"),
            group_table("Validation Group True Positive Rates", val_block["tprs"], "true_positive_rate"),
            summarize_metric_table("Locked Test Metrics", test_block["metrics"]),
            group_table("Locked Test Group Positive Rates", test_block["positive_rates"], "positive_rate"),
            group_table("Locked Test Group True Positive Rates", test_block["tprs"], "true_positive_rate"),
            "## Case Selection Policy",
            "",
            "- Validation cases were selected deterministically rather than by random sampling.",
            "- The bundle prioritizes high-risk rejections, threshold-edge cases, subgroup representatives, errors, and model disagreements when available.",
            f"- Selected validation cases: {len(selected_cases)}",
            "",
            "## Key Observations",
            "",
            f"- Validation AUC is {format_metric(val_block['metrics']['auc'])} and locked test AUC is {format_metric(test_block['metrics']['auc'])}.",
            f"- Validation recall is {format_metric(val_block['metrics']['recall'])} and locked test recall is {format_metric(test_block['metrics']['recall'])}.",
        ]
    )

    for note in fairness_observations(test_block["metrics"]):
        lines.append(f"- {note}")

    if warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in warnings:
            lines.append(f"- {warning}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison_metrics(
    args: argparse.Namespace,
    summary_path: Path | None,
    baseline_test: pd.DataFrame | None,
) -> tuple[str | None, dict[str, float] | None, str | None]:
    if summary_path and args.baseline_model:
        row = load_summary_row(summary_path, args.dataset, args.baseline_model)
        if row is not None:
            metrics = {}
            for metric in ["accuracy", "precision", "recall", "f1", "auc", "dp", "eo", "dir"]:
                value = summary_metric(row, metric)
                if value is not None:
                    metrics[metric] = value
            return str(row["model"]), metrics, summary_path.as_posix()

    if baseline_test is not None:
        metrics = compute_metric_block(baseline_test)["metrics"]
        label = args.baseline_model or str(baseline_test["model"].iloc[0])
        return label, metrics, "baseline test predictions"

    return None, None, summary_path.as_posix() if summary_path else None

def main() -> None:
    args = parse_args()
    artifacts_root = Path(args.artifacts_root)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.dataset, args.model)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest) if args.manifest else artifacts_root / "splits" / f"{args.dataset}_split_manifest.csv"
    val_path = Path(args.val_predictions) if args.val_predictions else derive_prediction_path(artifacts_root, args.dataset, args.model, "val")
    test_path = Path(args.test_predictions) if args.test_predictions else derive_prediction_path(artifacts_root, args.dataset, args.model, "test")
    summary_path = Path(args.summary_csv) if args.summary_csv else None

    manifest = load_csv(manifest_path)
    ensure_columns(manifest, REQUIRED_MANIFEST_COLUMNS, "split manifest")

    val_frame = align_types(load_csv(val_path))
    test_frame = align_types(load_csv(test_path))
    ensure_columns(val_frame, REQUIRED_PREDICTION_COLUMNS, "validation predictions")
    ensure_columns(test_frame, REQUIRED_PREDICTION_COLUMNS, "test predictions")

    warnings = []
    warnings.extend(validate_split(val_frame, manifest, args.dataset, "val", "validation predictions"))
    warnings.extend(validate_split(test_frame, manifest, args.dataset, "test", "test predictions"))

    baseline_val, baseline_test = load_baseline_predictions(args, artifacts_root)
    if baseline_val is not None:
        warnings.extend(validate_split(baseline_val, manifest, args.dataset, "val", "baseline validation predictions"))
    if baseline_test is not None:
        warnings.extend(validate_split(baseline_test, manifest, args.dataset, "test", "baseline test predictions"))

    val_block = compute_metric_block(val_frame)
    test_block = compute_metric_block(test_frame)

    case_frame = prepare_case_frame(val_frame, baseline_val, args.baseline_model, args.threshold)
    selected = select_cases(case_frame, args.case_count)
    extra_fields = extra_columns(selected if not selected.empty else case_frame)

    selected_csv = selected.copy()
    save_columns = [column for column in selected_csv.columns if column not in {"decision_margin", "error_strength", "prediction_gap", "group_distance"}]
    selected_csv = selected_csv[save_columns]
    selected_csv.to_csv(output_dir / "selected_cases.csv", index=False)

    for _, case_row in selected.iterrows():
        case_path = output_dir / f"case_{int(case_row['case_rank']):02d}.md"
        write_case_markdown(case_path, case_row, extra_fields, args.threshold)

    baseline_label, baseline_metrics, comparison_source = comparison_metrics(args, summary_path, baseline_test)

    write_audit_summary(
        output_dir / "audit_summary.md",
        args.dataset,
        args.model,
        manifest_path,
        val_path,
        test_path,
        summary_path,
        val_block,
        test_block,
        selected,
        warnings,
    )
    write_tradeoff_notes(
        output_dir / "tradeoff_notes.md",
        args.dataset,
        args.model,
        baseline_label,
        baseline_metrics,
        test_block["metrics"],
        comparison_source,
    )


if __name__ == "__main__":
    main()
