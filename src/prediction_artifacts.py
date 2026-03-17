#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prediction artifact builders for validation/test visibility and auditing.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd


def normalize_model_name(model_name: str) -> str:
    """Normalize model display names to stable folder names."""
    if not model_name:
        return "model"
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(model_name))
    normalized = normalized.replace("-", "_").replace(" ", "_")
    normalized = re.sub(r"__+", "_", normalized)
    return normalized.strip("_").lower()


def get_prediction_artifact_path(
    dataset_name: str,
    model_name: str,
    split_name: str,
    base_dir: str = os.path.join("results", "artifacts"),
) -> str:
    """Build a standard artifact path like results/artifacts/{dataset}/{model}/{split}_predictions.csv."""
    model_dir = normalize_model_name(model_name)
    return os.path.join(base_dir, dataset_name, model_dir, f"{split_name}_predictions.csv")


def _to_1d(values: Sequence, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional.")
    return arr


def _to_positive_class_proba(y_proba: Optional[Sequence], n_rows: int) -> np.ndarray:
    if y_proba is None:
        return np.full(n_rows, np.nan, dtype=float)

    arr = np.asarray(y_proba)
    if arr.ndim == 1:
        if len(arr) != n_rows:
            raise ValueError("y_proba length does not match y_true.")
        return arr.astype(float)
    if arr.ndim == 2:
        if arr.shape[0] != n_rows:
            raise ValueError("y_proba row count does not match y_true.")
        if arr.shape[1] == 1:
            return arr[:, 0].astype(float)
        return arr[:, 1].astype(float)
    raise ValueError("Unsupported y_proba shape.")


def build_prediction_artifact(
    dataset_name: str,
    model_name: str,
    split_name: str,
    row_ids: Iterable,
    y_true: Sequence,
    y_pred: Sequence,
    y_proba: Optional[Sequence],
    sensitive_values: Sequence,
    raw_features: Optional[pd.DataFrame] = None,
    extra_raw_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Build prediction artifact with explicit row ids and optional raw fields.
    """
    y_true_arr = _to_1d(y_true, "y_true")
    y_pred_arr = _to_1d(y_pred, "y_pred")
    row_id_arr = np.asarray(list(row_ids))
    sensitive_arr = _to_1d(sensitive_values, "sensitive_values")

    if not (len(row_id_arr) == len(y_true_arr) == len(y_pred_arr) == len(sensitive_arr)):
        raise ValueError("row_ids, y_true, y_pred, and sensitive_values must share the same length.")

    y_proba_arr = _to_positive_class_proba(y_proba, len(y_true_arr))

    artifact = pd.DataFrame(
        {
            "dataset": dataset_name,
            "model": normalize_model_name(model_name),
            "split": split_name,
            "row_id": row_id_arr,
            "y_true": y_true_arr,
            "y_pred": y_pred_arr,
            "y_proba": y_proba_arr,
            "sensitive_attr": sensitive_arr,
        }
    )

    if raw_features is not None and extra_raw_columns:
        for col in extra_raw_columns:
            if col in raw_features.columns:
                artifact[col] = raw_features.loc[row_id_arr, col].values

    return artifact


def export_prediction_artifact(artifact_df: pd.DataFrame, output_path: str) -> str:
    """Export prediction artifact CSV and return path."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    artifact_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def _model_predict_with_proba(model, X_split):
    """Return predictions and optional probabilities from a model."""
    y_pred = model.predict(X_split)
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_split)
        except Exception:
            y_proba = None
    return y_pred, y_proba


def build_and_export_prediction_artifact(
    dataset_name: str,
    model_name: str,
    split_name: str,
    model,
    X_split,
    y_split,
    X_raw_split: Optional[pd.DataFrame],
    sensitive_attr_name: str,
    base_dir: str = os.path.join("results", "artifacts"),
    extra_raw_columns: Optional[Sequence[str]] = None,
) -> str:
    """
    Convenience API: run prediction on one split and export artifact.
    """
    y_pred, y_proba = _model_predict_with_proba(model, X_split)
    if X_raw_split is not None and sensitive_attr_name in X_raw_split.columns:
        row_ids = X_raw_split.index
        sensitive_values = X_raw_split[sensitive_attr_name].values
    else:
        row_ids = np.arange(len(y_pred))
        sensitive_values = np.full(len(y_pred), np.nan)

    artifact_df = build_prediction_artifact(
        dataset_name=dataset_name,
        model_name=model_name,
        split_name=split_name,
        row_ids=row_ids,
        y_true=y_split,
        y_pred=y_pred,
        y_proba=y_proba,
        sensitive_values=sensitive_values,
        raw_features=X_raw_split,
        extra_raw_columns=extra_raw_columns,
    )
    output_path = get_prediction_artifact_path(
        dataset_name=dataset_name,
        model_name=model_name,
        split_name=split_name,
        base_dir=base_dir,
    )
    export_prediction_artifact(artifact_df, output_path)
    return output_path
