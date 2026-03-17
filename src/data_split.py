#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Explicit dataset splitting utilities for train/validation/test workflows.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _to_y_series(y: Any, index: pd.Index) -> pd.Series:
    """Convert target to Series while preserving row ids."""
    if isinstance(y, pd.Series):
        return y.reindex(index)
    return pd.Series(np.asarray(y), index=index, name="target")


def _subset_rows(data: Any, row_ids: pd.Index):
    """Subset by row ids for pandas, or by integer positions for arrays."""
    if hasattr(data, "loc"):
        return data.loc[row_ids]
    return np.asarray(data)[np.asarray(row_ids)]


def create_train_val_test_split(
    X,
    y,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Create explicit train/validation/test splits.

    Notes:
    - `val_size` is the validation proportion within the train+val subset.
    - Original row ids are preserved in split indices.
    """
    if len(X) != len(y):
        raise ValueError("X and y must have the same length.")
    if not (0 < test_size < 1):
        raise ValueError("test_size must be in (0, 1).")
    if not (0 < val_size < 1):
        raise ValueError("val_size must be in (0, 1).")

    row_ids = X.index if hasattr(X, "index") else pd.Index(np.arange(len(X)))
    y_series = _to_y_series(y, row_ids)

    stratify_first = y_series if stratify else None
    train_val_ids, test_ids = train_test_split(
        row_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_first,
    )

    y_train_val = y_series.loc[train_val_ids]
    stratify_second = y_train_val if stratify else None
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=val_size,
        random_state=random_state,
        stratify=stratify_second,
    )

    indices = {
        "train": pd.Index(train_ids),
        "val": pd.Index(val_ids),
        "test": pd.Index(test_ids),
    }

    splits = {
        split_name: {
            "X": _subset_rows(X, split_ids),
            "y": y_series.loc[split_ids],
        }
        for split_name, split_ids in indices.items()
    }

    return {
        "splits": splits,
        "indices": indices,
        "params": {
            "test_size": test_size,
            "val_size": val_size,
            "random_state": random_state,
            "stratify": stratify,
        },
    }


def build_split_manifest(indices_dict: Dict[str, pd.Index], dataset_name: str) -> pd.DataFrame:
    """
    Build a long-form split manifest with one row per sample.
    """
    records = []
    for split_name, idx in indices_dict.items():
        for row_id in idx:
            records.append(
                {
                    "dataset": dataset_name,
                    "row_id": row_id,
                    "split": split_name,
                }
            )
    return pd.DataFrame(records, columns=["dataset", "row_id", "split"])


def export_split_manifest(manifest_df: pd.DataFrame, output_path: str) -> str:
    """
    Export split manifest CSV and return output path.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    manifest_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path

