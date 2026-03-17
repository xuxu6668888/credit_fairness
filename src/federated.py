"""
Backward-compatible wrapper for federated simulation.
"""

from __future__ import annotations

from .federated_simulation import (
    FederatedStyleGBModel,
    build_non_iid_client_indices_by_hours,
    run_federated_style_gb,
)


class FederatedGBSoftVoting(FederatedStyleGBModel):
    """
    Compatibility alias for older code paths.
    """


def create_non_iid_splits_by_feature_indices(
    sort_values,
    num_clients: int = 3,
    random_state: int | None = None,
):
    """
    Compatibility helper retained for legacy callers.
    """
    return build_non_iid_client_indices_by_hours(sort_values, num_clients=num_clients)


def split_by_indices(X, y, sensitive, indices_list):
    """
    Compatibility helper retained for legacy callers.
    """
    import numpy as np

    def _index_rows(data, indices):
        if hasattr(data, "iloc"):
            return data.iloc[indices]
        return data[indices]

    splits = []
    y_array = np.asarray(y)
    sensitive_array = np.asarray(sensitive)
    for idx in indices_list:
        splits.append((_index_rows(X, idx), y_array[idx], sensitive_array[idx]))
    return splits


def train_federated_gb(
    X_train,
    y_train,
    sensitive,
    raw_X_train,
    num_clients: int = 3,
    base_params: dict | None = None,
    random_state: int = 42,
):
    """
    Compatibility entrypoint; delegates to the new simulation module.
    """
    return run_federated_style_gb(
        X_train=X_train,
        y_train=y_train,
        sensitive=sensitive,
        raw_X_train=raw_X_train,
        num_clients=num_clients,
        base_params=base_params,
        random_state=random_state,
    )
