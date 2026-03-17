#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fairness-aware preprocessing utilities.

Design:
- Split logic is owned by `src.data_split`.
- This module transforms already-split data.
- Backward-compatible `fair_preprocess_data` remains as a thin wrapper.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.data_split import create_train_val_test_split


def _ensure_series(y: Any, index: pd.Index, name: str = "target") -> pd.Series:
    """Return y as a Series aligned to index."""
    if isinstance(y, pd.Series):
        return y.reindex(index)
    return pd.Series(np.asarray(y), index=index, name=name)


def fair_feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    sensitive_attr: str,
    correlation_threshold: float = 0.7,
):
    """
    Correlation-based feature filtering against the sensitive attribute.

    The sensitive attribute is always retained.
    """
    if sensitive_attr not in X.columns:
        raise ValueError(f"Sensitive attribute '{sensitive_attr}' not found in features.")

    X_encoded = X.copy()
    for col in X_encoded.columns:
        if X_encoded[col].dtype == "object" or isinstance(X_encoded[col].dtype, pd.CategoricalDtype):
            encoder = LabelEncoder()
            X_encoded[col] = encoder.fit_transform(X_encoded[col].astype(str))

    correlation_matrix = X_encoded.corr(numeric_only=True)
    sensitive_correlation = correlation_matrix[sensitive_attr].abs()

    selected_features = [
        col
        for col in X.columns
        if col == sensitive_attr or sensitive_correlation.get(col, 0.0) < correlation_threshold
    ]
    return X[selected_features].copy(), selected_features


def fair_data_balancing(
    X: pd.DataFrame,
    y: pd.Series,
    sensitive_attr: str,
    method: str = "smote",
    random_state: int = 42,
):
    """
    Joint balancing across (sensitive_attr, y) groups.
    """
    if sensitive_attr not in X.columns:
        raise ValueError(f"Sensitive attribute '{sensitive_attr}' not found in features.")

    y_series = _ensure_series(y, X.index)
    sensitive_values = X[sensitive_attr].astype(str)
    joint_label = sensitive_values + "_" + y_series.astype(str)

    min_group_count = int(joint_label.value_counts().min())
    if min_group_count <= 1:
        # Too few samples to run nearest-neighbor oversampling safely.
        return X.copy(), y_series.copy()

    k_neighbors = min(5, min_group_count - 1)

    X_encoded = X.copy()
    label_encoders = {}
    cat_cols = []

    for col in X.columns:
        if X[col].dtype == "object" or isinstance(X[col].dtype, pd.CategoricalDtype):
            encoder = LabelEncoder()
            X_encoded[col] = encoder.fit_transform(X[col].astype(str))
            label_encoders[col] = encoder
            cat_cols.append(col)

    if method == "smote":
        sampler = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    elif method == "adasyn":
        sampler = ADASYN(random_state=random_state, n_neighbors=k_neighbors)
    elif method == "smoteenn":
        sampler = SMOTEENN(random_state=random_state, smote=SMOTE(k_neighbors=k_neighbors))
    else:
        raise ValueError(f"Unknown balancing method: {method}")

    X_resampled, joint_resampled = sampler.fit_resample(X_encoded, joint_label)
    y_resampled = pd.Series(joint_resampled).str.split("_").str[-1].astype(int)
    X_balanced = pd.DataFrame(X_resampled, columns=X.columns)

    for col in cat_cols:
        encoder = label_encoders[col]
        X_balanced[col] = np.clip(X_balanced[col], 0, len(encoder.classes_) - 1)
        X_balanced[col] = encoder.inverse_transform(X_balanced[col].astype(int))

    return X_balanced, y_resampled


def group_balancing(
    X: pd.DataFrame,
    y: pd.Series,
    sensitive_attr: str,
    random_state: int = 42,
):
    """
    Balance each sensitive group to a common size, with near 50/50 class mix.
    """
    if sensitive_attr not in X.columns:
        raise ValueError(f"Sensitive attribute '{sensitive_attr}' not found in features.")

    rng = np.random.RandomState(random_state)
    y_series = _ensure_series(y, X.index)
    groups = X[sensitive_attr].dropna().unique().tolist()

    if not groups:
        return X.copy(), y_series.copy()

    target_group_size = max(int((X[sensitive_attr] == g).sum()) for g in groups)
    target_pos = target_group_size // 2
    target_neg = target_group_size - target_pos

    X_parts = []
    y_parts = []

    for group in groups:
        group_mask = X[sensitive_attr] == group
        X_group = X[group_mask]
        y_group = y_series[group_mask]

        for cls, target_n in [(1, target_pos), (0, target_neg)]:
            X_cls = X_group[y_group == cls]
            if len(X_cls) == 0:
                continue

            replace = len(X_cls) < target_n
            sampled_idx = rng.choice(X_cls.index.to_numpy(), size=target_n, replace=replace)
            X_sampled = X_cls.loc[sampled_idx]
            y_sampled = pd.Series(np.full(target_n, cls, dtype=int), index=X_sampled.index)

            X_parts.append(X_sampled)
            y_parts.append(y_sampled)

    if not X_parts:
        return X.copy(), y_series.copy()

    X_balanced = pd.concat(X_parts, axis=0)
    y_balanced = pd.concat(y_parts, axis=0)

    shuffle_order = rng.permutation(len(X_balanced))
    X_balanced = X_balanced.iloc[shuffle_order].reset_index(drop=True)
    y_balanced = y_balanced.iloc[shuffle_order].reset_index(drop=True)

    return X_balanced, y_balanced


def preprocess_from_splits(
    splits: Dict[str, Dict[str, Any]],
    sensitive_attr: str,
    feature_selection: bool = True,
    correlation_threshold: float = 0.7,
    data_balancing: bool = True,
    balancing_method: str = "smote",
    random_state: int = 42,
):
    """
    Transform already-split data.

    Responsibilities:
    - feature selection
    - balancing on train only
    - encoding/scaling
    """
    required = {"train", "val", "test"}
    if not required.issubset(set(splits.keys())):
        raise ValueError("splits must contain train/val/test keys.")

    X_train_full = splits["train"]["X"].copy()
    X_val_full = splits["val"]["X"].copy()
    X_test_full = splits["test"]["X"].copy()

    y_train_unbalanced_raw = _ensure_series(splits["train"]["y"], X_train_full.index, name="y")
    y_val = _ensure_series(splits["val"]["y"], X_val_full.index, name="y")
    y_test = _ensure_series(splits["test"]["y"], X_test_full.index, name="y")

    if feature_selection:
        X_train_unbalanced_raw, selected_features = fair_feature_selection(
            X_train_full,
            y_train_unbalanced_raw,
            sensitive_attr,
            correlation_threshold,
        )
    else:
        selected_features = X_train_full.columns.tolist()
        X_train_unbalanced_raw = X_train_full[selected_features].copy()

    X_val_raw = X_val_full[selected_features].copy()
    X_test_raw = X_test_full[selected_features].copy()

    if data_balancing:
        if balancing_method == "group":
            X_train_raw, y_train = group_balancing(
                X_train_unbalanced_raw,
                y_train_unbalanced_raw,
                sensitive_attr,
                random_state=random_state,
            )
        elif balancing_method in {"smote", "adasyn", "smoteenn"}:
            X_train_raw, y_train = fair_data_balancing(
                X_train_unbalanced_raw,
                y_train_unbalanced_raw,
                sensitive_attr,
                method=balancing_method,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unknown balancing method: {balancing_method}")
    else:
        X_train_raw = X_train_unbalanced_raw.copy()
        y_train = y_train_unbalanced_raw.copy()

    numerical_cols = X_train_raw.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X_train_raw.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ],
        remainder="drop",
    )

    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_val_processed = preprocessor.transform(X_val_raw)
    X_test_processed = preprocessor.transform(X_test_raw)

    if categorical_cols:
        cat_encoder = preprocessor.named_transformers_["cat"]
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols).tolist()
        feature_names = numerical_cols + cat_feature_names
    else:
        feature_names = numerical_cols

    return {
        "X_train": X_train_processed,
        "X_val": X_val_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "y_train_raw": y_train_unbalanced_raw,
        "y_train_unbalanced_raw": y_train_unbalanced_raw,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "selected_features": selected_features,
        # Raw split snapshots
        "X_train_raw": X_train_raw,
        "X_train_unbalanced_raw": X_train_unbalanced_raw,
        "X_val_raw": X_val_raw,
        "X_test_raw": X_test_raw,
        # Full raw split snapshots (before feature selection)
        "X_train_full": X_train_full,
        "X_val_full": X_val_full,
        "X_test_full": X_test_full,
        "split_indices": {
            "train": X_train_full.index,
            "val": X_val_full.index,
            "test": X_test_full.index,
        },
    }


def fair_preprocess_data(
    X,
    y,
    sensitive_attr,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 42,
    feature_selection: bool = True,
    correlation_threshold: float = 0.7,
    data_balancing: bool = True,
    balancing_method: str = "smote",
):
    """
    Backward-compatible wrapper.

    The split itself is delegated to `src.data_split.create_train_val_test_split`.
    """
    split_result = create_train_val_test_split(
        X,
        y,
        test_size=test_size,
        val_size=validation_size,
        random_state=random_state,
        stratify=True,
    )

    processed = preprocess_from_splits(
        split_result["splits"],
        sensitive_attr=sensitive_attr,
        feature_selection=feature_selection,
        correlation_threshold=correlation_threshold,
        data_balancing=data_balancing,
        balancing_method=balancing_method,
        random_state=random_state,
    )

    processed["split_indices"] = split_result["indices"]
    return processed


if __name__ == "__main__":
    from src.data_loader import load_data

    data = load_data("german")
    processed = fair_preprocess_data(
        data["X"],
        data["y"],
        sensitive_attr="personal_status",
        feature_selection=True,
        correlation_threshold=0.7,
        data_balancing=True,
        balancing_method="smote",
    )
    print("Preprocessing complete.")
    print(f"Train shape: {processed['X_train'].shape}")
    print(f"Val shape: {processed['X_val'].shape}")
    print(f"Test shape: {processed['X_test'].shape}")
