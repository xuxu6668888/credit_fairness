"""
Federated-style simulation utilities for GradientBoosting models.

This module supports:
1. Single-round federated-style simulation (legacy path)
2. Single-machine, round-based federated-style simulation

Both are engineering simulations for non-IID collaboration and are not
standard parameter-averaging federated optimization (e.g., FedAvg).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .fairness_metrics import calculate_all_fairness_metrics


def _to_dense(matrix):
    """Convert sparse-like matrices to dense arrays when needed."""
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return matrix


def _index_rows(data, indices):
    """Index rows for both pandas and ndarray-like inputs."""
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    return data[indices]


def _safe_auc(y_true, y_proba):
    """Return AUC when valid, otherwise np.nan."""
    try:
        return float(roc_auc_score(y_true, y_proba))
    except Exception:
        return np.nan


def build_non_iid_client_indices_by_hours(
    hours_per_week: Sequence[float], num_clients: int = 3
) -> List[np.ndarray]:
    """
    Build contiguous non-IID splits by sorting `hours-per-week`.
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    order = np.argsort(np.asarray(hours_per_week), kind="mergesort")
    return [np.asarray(chunk) for chunk in np.array_split(order, num_clients)]


def build_client_metadata(
    client_id: str,
    y_client: Sequence[int],
    sensitive_client: Sequence[Any],
    hours_per_week_client: Sequence[float],
    all_sensitive_groups: Sequence[Any],
) -> Dict[str, Any]:
    """
    Build metadata for one client shard.
    """
    y_arr = np.asarray(y_client)
    sensitive_arr = np.asarray(sensitive_client)
    hours_arr = np.asarray(hours_per_week_client, dtype=float)
    sample_count = int(len(y_arr))

    local_groups, local_counts = np.unique(sensitive_arr, return_counts=True)
    sensitive_distribution = {
        str(group): int(count) for group, count in zip(local_groups, local_counts)
    }
    missing_sensitive_groups = [
        str(group) for group in all_sensitive_groups if group not in set(local_groups.tolist())
    ]

    if sample_count == 0:
        positive_rate = np.nan
        hours_min = np.nan
        hours_max = np.nan
        hours_mean = np.nan
    else:
        positive_rate = float(np.mean(y_arr))
        hours_min = float(np.min(hours_arr))
        hours_max = float(np.max(hours_arr))
        hours_mean = float(np.mean(hours_arr))

    return {
        "client_id": client_id,
        "sample_count": sample_count,
        "positive_rate": positive_rate,
        "sensitive_distribution": sensitive_distribution,
        "hours_per_week_min": hours_min,
        "hours_per_week_max": hours_max,
        "hours_per_week_mean": hours_mean,
        "missing_sensitive_groups": missing_sensitive_groups,
    }


def train_local_gradient_boosting(
    X_local,
    y_local,
    sample_weight=None,
    base_params: Dict[str, Any] | None = None,
    random_state: int = 42,
) -> GradientBoostingClassifier:
    """
    Train one local client model.
    """
    params = dict(base_params or {})
    params.setdefault("random_state", random_state)
    model = GradientBoostingClassifier(**params)
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)
    model.fit(_to_dense(X_local), np.asarray(y_local), **fit_kwargs)
    return model


def compute_client_weights(client_metadata: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """
    Compute weighted soft-voting weights by sample count.
    """
    total_samples = sum(int(item.get("sample_count", 0)) for item in client_metadata)
    if total_samples <= 0:
        raise ValueError("Total client sample count must be positive.")

    return {
        item["client_id"]: float(item.get("sample_count", 0)) / float(total_samples)
        for item in client_metadata
    }


def compute_group_label_sample_weights(
    y_local,
    sensitive_local,
    max_weight_ratio: float = 4.0,
) -> np.ndarray:
    """
    Build local sample weights by inverse frequency of (sensitive, label).

    This emphasizes underrepresented subgroup-label pairs (especially
    disadvantaged positives) during local client training.
    """
    y_arr = np.asarray(y_local)
    s_arr = np.asarray(sensitive_local)
    if len(y_arr) == 0:
        return np.asarray([], dtype=float)
    if len(y_arr) != len(s_arr):
        raise ValueError("y_local and sensitive_local length mismatch.")

    key_counts: Dict[tuple, int] = {}
    for yi, si in zip(y_arr, s_arr):
        key = (str(si), int(yi))
        key_counts[key] = key_counts.get(key, 0) + 1

    num_keys = max(1, len(key_counts))
    total = float(len(y_arr))
    raw = np.zeros(len(y_arr), dtype=float)
    for idx, (yi, si) in enumerate(zip(y_arr, s_arr)):
        key = (str(si), int(yi))
        freq = float(key_counts.get(key, 1))
        raw[idx] = total / (num_keys * freq)

    raw = raw / max(1e-12, float(np.mean(raw)))
    ratio = max(1.0, float(max_weight_ratio))
    clipped = np.clip(raw, 1.0 / ratio, ratio)
    clipped = clipped / max(1e-12, float(np.mean(clipped)))
    return clipped


def _build_client_partitions(
    X_train,
    y_train,
    sensitive,
    raw_X_train,
    num_clients: int,
    split_feature: str,
):
    """Build non-IID client partitions and metadata."""
    if raw_X_train is None or split_feature not in raw_X_train.columns:
        raise ValueError(f"raw_X_train must include column '{split_feature}'")

    y_arr = np.asarray(y_train)
    sensitive_arr = np.asarray(sensitive)
    split_values = raw_X_train[split_feature].values
    if not (len(y_arr) == len(sensitive_arr) == len(split_values)):
        raise ValueError("X/y/sensitive/raw split column lengths must match")

    indices_list = build_non_iid_client_indices_by_hours(
        split_values, num_clients=num_clients
    )
    all_sensitive_groups = np.unique(sensitive_arr).tolist()

    client_partitions: Dict[str, Dict[str, Any]] = {}
    client_metadata: List[Dict[str, Any]] = []
    for idx, client_indices in enumerate(indices_list):
        client_id = f"client_{idx}"
        X_local = _index_rows(X_train, client_indices)
        y_local = y_arr[client_indices]
        sensitive_local = sensitive_arr[client_indices]
        split_local = split_values[client_indices]

        metadata = build_client_metadata(
            client_id=client_id,
            y_client=y_local,
            sensitive_client=sensitive_local,
            hours_per_week_client=split_local,
            all_sensitive_groups=all_sensitive_groups,
        )
        client_metadata.append(metadata)
        client_partitions[client_id] = {
            "X": X_local,
            "y": y_local,
            "sensitive": sensitive_local,
            "split_values": split_local,
            "metadata": metadata,
        }
    return client_partitions, client_metadata


def select_clients_for_round(
    round_idx: int,
    client_ids: Sequence[str],
    client_selection: str | int | float | Dict[str, Any] = "all",
    random_state: int = 42,
) -> List[str]:
    """
    Round scheduling layer for client participation.

    Supported values:
    - "all": all clients participate
    - int: fixed number of sampled clients per round
    - float in (0, 1]: sampled fraction per round
    - dict:
      - {"strategy": "all"}
      - {"strategy": "fixed_count", "count": 2}
      - {"strategy": "fraction", "fraction": 0.67, "min_clients": 1}
      - {"strategy": "round_robin", "count": 1}
      - {"strategy": "schedule", "schedule": [["client_0"], ["client_1", "client_2"]]}
    """
    ordered_ids = list(client_ids)
    if not ordered_ids:
        return []

    if client_selection is None or client_selection == "all":
        return ordered_ids

    rng = np.random.default_rng(int(random_state) + int(round_idx) * 9973)
    num_clients = len(ordered_ids)

    if isinstance(client_selection, int):
        count = max(1, min(num_clients, int(client_selection)))
        picks = rng.choice(ordered_ids, size=count, replace=False)
        return sorted(picks.tolist())

    if isinstance(client_selection, float):
        if client_selection <= 0:
            raise ValueError("client_selection as float must be > 0")
        count = max(1, int(np.ceil(num_clients * float(client_selection))))
        count = min(num_clients, count)
        picks = rng.choice(ordered_ids, size=count, replace=False)
        return sorted(picks.tolist())

    if isinstance(client_selection, dict):
        strategy = client_selection.get("strategy", "all")
        if strategy == "all":
            return ordered_ids

        if strategy == "fixed_count":
            count = max(1, min(num_clients, int(client_selection.get("count", num_clients))))
            picks = rng.choice(ordered_ids, size=count, replace=False)
            return sorted(picks.tolist())

        if strategy == "fraction":
            fraction = float(client_selection.get("fraction", 1.0))
            if fraction <= 0:
                raise ValueError("fraction must be > 0")
            min_clients = max(1, int(client_selection.get("min_clients", 1)))
            count = max(min_clients, int(np.ceil(num_clients * fraction)))
            count = min(num_clients, count)
            picks = rng.choice(ordered_ids, size=count, replace=False)
            return sorted(picks.tolist())

        if strategy == "round_robin":
            count = max(1, min(num_clients, int(client_selection.get("count", 1))))
            offset = ((int(round_idx) - 1) * count) % num_clients
            extended = ordered_ids + ordered_ids
            return extended[offset: offset + count]

        if strategy == "schedule":
            schedule = client_selection.get("schedule", [])
            if not schedule:
                return ordered_ids
            round_clients = schedule[(int(round_idx) - 1) % len(schedule)]
            if isinstance(round_clients, str):
                round_clients = [round_clients]
            selected = [cid for cid in round_clients if cid in ordered_ids]
            return selected or ordered_ids

        raise ValueError(f"Unsupported client_selection strategy: {strategy}")

    raise ValueError(f"Unsupported client_selection type: {type(client_selection)!r}")


def train_local_models_for_round(
    round_idx: int,
    selected_clients: Sequence[str],
    client_partitions: Dict[str, Dict[str, Any]],
    base_params: Dict[str, Any] | None = None,
    random_state: int = 42,
    local_sample_rate: float = 1.0,
    fairness_reweighting: bool = True,
    reweighting_max_ratio: float = 4.0,
):
    """
    Train local models for selected clients in one communication round.
    """
    if local_sample_rate <= 0 or local_sample_rate > 1:
        raise ValueError("local_sample_rate must be in (0, 1].")

    round_models: Dict[str, GradientBoostingClassifier] = {}
    client_training_snapshot: List[Dict[str, Any]] = []

    for idx, client_id in enumerate(selected_clients):
        client_payload = client_partitions.get(client_id)
        if client_payload is None:
            continue

        X_local_full = client_payload["X"]
        y_local_full = np.asarray(client_payload["y"])
        sensitive_local_full = np.asarray(client_payload["sensitive"])
        total_count = int(len(y_local_full))
        if total_count == 0:
            continue

        sampled_indices = np.arange(total_count)
        if local_sample_rate < 1.0 and total_count > 1:
            sample_size = max(2, int(np.ceil(total_count * local_sample_rate)))
            sample_size = min(total_count, sample_size)
            rng = np.random.default_rng(
                int(random_state) + int(round_idx) * 10007 + int(idx)
            )
            sampled_indices = np.sort(rng.choice(total_count, size=sample_size, replace=False))

        X_local_round = _index_rows(X_local_full, sampled_indices)
        y_local_round = y_local_full[sampled_indices]
        sensitive_local_round = sensitive_local_full[sampled_indices]

        local_sample_weight = None
        if fairness_reweighting:
            local_sample_weight = compute_group_label_sample_weights(
                y_local=y_local_round,
                sensitive_local=sensitive_local_round,
                max_weight_ratio=reweighting_max_ratio,
            )

        model = train_local_gradient_boosting(
            X_local_round,
            y_local_round,
            sample_weight=local_sample_weight,
            base_params=base_params,
            random_state=int(random_state) + int(round_idx) * 101 + int(idx),
        )
        round_models[client_id] = model
        local_pred = model.predict(X_local_round)
        local_dir = _safe_local_dir(
            y_true_local=y_local_round,
            y_pred_local=local_pred,
            sensitive_local=sensitive_local_round,
        )

        client_training_snapshot.append(
            {
                "client_id": client_id,
                "round": int(round_idx),
                "total_local_samples": total_count,
                "sample_count": int(len(y_local_round)),
                "sample_rate": float(len(y_local_round) / total_count),
                "fairness_reweighting": bool(fairness_reweighting),
                "reweighting_max_ratio": float(reweighting_max_ratio),
                "sample_weight_min": (
                    float(np.min(local_sample_weight))
                    if local_sample_weight is not None and len(local_sample_weight) > 0
                    else np.nan
                ),
                "sample_weight_max": (
                    float(np.max(local_sample_weight))
                    if local_sample_weight is not None and len(local_sample_weight) > 0
                    else np.nan
                ),
                "local_dir": float(local_dir) if np.isfinite(local_dir) else np.nan,
            }
        )

    return round_models, client_training_snapshot


def _safe_local_dir(y_true_local, y_pred_local, sensitive_local) -> float:
    """Compute local DIR safely for aggregation weighting."""
    try:
        fair = calculate_all_fairness_metrics(
            np.asarray(y_true_local),
            np.asarray(y_pred_local),
            np.asarray(sensitive_local),
            verbose=False,
        )
        value = float(fair.get("Disparate Impact Ratio (DIR)", np.nan))
        if np.isfinite(value):
            return float(np.clip(value, 0.0, 1.0))
        return np.nan
    except Exception:
        return np.nan


def _compute_dir_weight_factor(
    local_dir: float,
    dir_target: float = 0.8,
    fairness_strength: float = 2.0,
    min_factor: float = 0.05,
    bonus_strength: float = 0.2,
) -> float:
    """
    Convert local DIR into a server aggregation factor.

    - local DIR below target: penalize weight aggressively
    - local DIR above target: optionally give small bonus
    """
    if not np.isfinite(local_dir):
        return float(min_factor)

    target = float(np.clip(dir_target, 1e-6, 1.0))
    strength = max(0.0, float(fairness_strength))
    floor = float(np.clip(min_factor, 1e-6, 1.0))
    bonus = max(0.0, float(bonus_strength))

    if local_dir < target:
        # Power-law penalization preserves relative differences among low-DIR clients.
        # This avoids collapsing many clients to the same floor factor.
        ratio = max(1e-6, float(local_dir)) / target
        factor = ratio ** strength
        return float(max(floor, factor))

    if target >= 1.0:
        return 1.0
    headroom_ratio = (float(local_dir) - target) / (1.0 - target)
    return float(1.0 + bonus * max(0.0, headroom_ratio))


def _compute_round_member_weights(
    ensemble_members: Sequence[Dict[str, Any]],
    current_round: int,
    round_decay: float = 1.0,
) -> Dict[str, float]:
    """Compute normalized member weights for one round state."""
    if round_decay <= 0:
        raise ValueError("round_decay must be positive.")

    raw_weights: Dict[str, float] = {}
    for member in ensemble_members:
        age = max(0, int(current_round) - int(member["round"]))
        raw_weights[member["member_id"]] = float(member["base_weight"]) * (float(round_decay) ** age)

    total_weight = float(sum(raw_weights.values()))
    if total_weight <= 0:
        if not raw_weights:
            return {}
        uniform = 1.0 / float(len(raw_weights))
        return {member_id: uniform for member_id in raw_weights}

    return {member_id: value / total_weight for member_id, value in raw_weights.items()}


def _aggregate_weights_by_client(
    ensemble_members: Sequence[Dict[str, Any]],
    member_weights: Dict[str, float],
) -> Dict[str, float]:
    """Aggregate member weights into per-client effective weights."""
    client_weights: Dict[str, float] = {}
    for member in ensemble_members:
        member_weight = float(member_weights.get(member["member_id"], 0.0))
        client_weights[member["client_id"]] = (
            float(client_weights.get(member["client_id"], 0.0)) + member_weight
        )
    return client_weights


def aggregate_round_models(
    round_idx: int,
    ensemble_members: List[Dict[str, Any]],
    round_models: Dict[str, GradientBoostingClassifier],
    base_client_weights: Dict[str, float],
    round_decay: float = 1.0,
    client_training_snapshot: Sequence[Dict[str, Any]] | None = None,
    fairness_aware_aggregation: bool = True,
    aggregation_dir_target: float = 0.8,
    aggregation_fairness_strength: float = 2.0,
    aggregation_min_factor: float = 0.05,
    aggregation_bonus_strength: float = 0.2,
) -> Dict[str, Any]:
    """
    Server-side aggregation hook for one round.

    Mechanism: cumulative weighted soft voting across all round-trained client
    models. This is a round-based federated-style ensemble refinement.
    """
    local_dir_by_client: Dict[str, float] = {}
    if client_training_snapshot is not None:
        for item in client_training_snapshot:
            cid = str(item.get("client_id"))
            value = item.get("local_dir", np.nan)
            try:
                local_dir_by_client[cid] = float(value)
            except Exception:
                local_dir_by_client[cid] = np.nan

    round_factor_by_client: Dict[str, float] = {}
    for client_id in round_models.keys():
        if fairness_aware_aggregation:
            local_dir = local_dir_by_client.get(client_id, np.nan)
            factor = _compute_dir_weight_factor(
                local_dir=local_dir,
                dir_target=aggregation_dir_target,
                fairness_strength=aggregation_fairness_strength,
                min_factor=aggregation_min_factor,
                bonus_strength=aggregation_bonus_strength,
            )
        else:
            factor = 1.0
        round_factor_by_client[client_id] = float(factor)

    start_len = len(ensemble_members)
    for offset, (client_id, model) in enumerate(round_models.items()):
        member_id = f"r{int(round_idx)}_{client_id}_{start_len + offset}"
        adjusted_base_weight = (
            float(base_client_weights.get(client_id, 0.0))
            * float(round_factor_by_client.get(client_id, 1.0))
        )
        ensemble_members.append(
            {
                "member_id": member_id,
                "round": int(round_idx),
                "client_id": client_id,
                "model": model,
                "base_weight": adjusted_base_weight,
                "round_factor": float(round_factor_by_client.get(client_id, 1.0)),
                "local_dir": float(local_dir_by_client.get(client_id, np.nan)),
            }
        )

    if not ensemble_members:
        raise ValueError("No ensemble members available for aggregation.")

    member_weights = _compute_round_member_weights(
        ensemble_members, current_round=round_idx, round_decay=round_decay
    )
    client_weights = _aggregate_weights_by_client(ensemble_members, member_weights)

    return {
        "round": int(round_idx),
        "ensemble_members": ensemble_members,
        "member_weights": member_weights,
        "client_weights": client_weights,
        "round_local_dir": local_dir_by_client,
        "round_factor_by_client": round_factor_by_client,
        "fairness_aware_aggregation": bool(fairness_aware_aggregation),
        "aggregation_method": (
            "cumulative weighted soft voting across round-trained client models "
            f"(round_decay={float(round_decay):.4f}, "
            f"fairness_aware_aggregation={bool(fairness_aware_aggregation)})"
        ),
        "active_member_count": len(ensemble_members),
    }


def _predict_proba_with_ensemble(
    X,
    ensemble_members: Sequence[Dict[str, Any]],
    member_weights: Dict[str, float],
):
    """Predict probabilities with a weighted ensemble member state."""
    if not ensemble_members:
        raise ValueError("ensemble_members must be non-empty")

    X_dense = _to_dense(X)
    first_model = ensemble_members[0]["model"]
    proba_shape = first_model.predict_proba(X_dense).shape
    weighted_proba = np.zeros(proba_shape, dtype=float)

    for member in ensemble_members:
        weight = float(member_weights.get(member["member_id"], 0.0))
        if weight <= 0.0:
            continue
        weighted_proba += weight * member["model"].predict_proba(X_dense)
    return weighted_proba


def evaluate_round_global_model(
    X_eval,
    y_eval,
    sensitive_eval,
    aggregation_state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate current round global predictor on metrics + fairness.
    """
    y_true = np.asarray(y_eval)
    sensitive_arr = np.asarray(sensitive_eval)
    y_proba = _predict_proba_with_ensemble(
        X_eval,
        aggregation_state["ensemble_members"],
        aggregation_state["member_weights"],
    )[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    perf = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": _safe_auc(y_true, y_proba),
    }
    fairness = calculate_all_fairness_metrics(
        y_true, y_pred, sensitive_arr, verbose=False
    )
    return {
        **perf,
        "Demographic Parity (DP)": float(fairness.get("Demographic Parity (DP)", np.nan)),
        "Equal Opportunity (EO)": float(fairness.get("Equal Opportunity (EO)", np.nan)),
        "Disparate Impact Ratio (DIR)": float(
            fairness.get("Disparate Impact Ratio (DIR)", np.nan)
        ),
    }


def build_round_log(
    round_idx: int,
    selected_clients: Sequence[str],
    round_client_weights: Dict[str, float],
    sample_count: int,
    round_metrics: Dict[str, Any],
    client_training_snapshot: Sequence[Dict[str, Any]] | None = None,
    aggregation_state: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Build one structured round log entry.
    """
    log = {
        "round": int(round_idx),
        "selected_clients": list(selected_clients),
        "client_weights": {k: float(v) for k, v in dict(round_client_weights).items()},
        "sample_count": int(sample_count),
        "accuracy": float(round_metrics.get("accuracy", np.nan)),
        "precision": float(round_metrics.get("precision", np.nan)),
        "recall": float(round_metrics.get("recall", np.nan)),
        "f1": float(round_metrics.get("f1", np.nan)),
        "auc": float(round_metrics.get("auc", np.nan)),
        "Demographic Parity (DP)": float(
            round_metrics.get("Demographic Parity (DP)", np.nan)
        ),
        "Equal Opportunity (EO)": float(
            round_metrics.get("Equal Opportunity (EO)", np.nan)
        ),
        "Disparate Impact Ratio (DIR)": float(
            round_metrics.get("Disparate Impact Ratio (DIR)", np.nan)
        ),
    }
    if client_training_snapshot is not None:
        log["client_training_snapshot"] = [dict(item) for item in client_training_snapshot]
    if aggregation_state is not None:
        log["aggregation_summary"] = {
            "active_member_count": int(aggregation_state.get("active_member_count", 0)),
            "aggregation_method": aggregation_state.get("aggregation_method", ""),
            "fairness_aware_aggregation": bool(
                aggregation_state.get("fairness_aware_aggregation", False)
            ),
            "round_local_dir": {
                k: (float(v) if np.isfinite(v) else np.nan)
                for k, v in dict(aggregation_state.get("round_local_dir", {})).items()
            },
            "round_factor_by_client": {
                k: float(v)
                for k, v in dict(aggregation_state.get("round_factor_by_client", {})).items()
            },
            "aggregated_client_weights": {
                k: float(v)
                for k, v in dict(aggregation_state.get("client_weights", {})).items()
            },
        }
    return log


class FederatedStyleGBModel:
    """
    Single-round federated-style ensemble with weighted soft voting.
    """

    def __init__(
        self,
        client_models: Dict[str, GradientBoostingClassifier],
        client_metadata: Sequence[Dict[str, Any]],
        client_weights: Dict[str, float],
        split_feature: str = "hours-per-week",
    ):
        if not client_models:
            raise ValueError("client_models must be non-empty")

        self.client_models = dict(client_models)
        self.client_metadata = [dict(item) for item in client_metadata]
        self.client_weights = dict(client_weights)
        self.split_feature = split_feature
        self.aggregation_method = "weighted soft voting"
        self.federated_summary = {
            "mode": "single-round federated-style simulation",
            "split_feature": split_feature,
            "num_clients": len(self.client_metadata),
            "trained_clients": len(self.client_models),
            "total_samples": int(sum(item["sample_count"] for item in self.client_metadata)),
            "aggregation_method": self.aggregation_method,
            "client_weights": dict(self.client_weights),
        }

    def predict_proba(self, X):
        """
        Weighted soft voting: sum_i w_i * p_i(x)
        """
        X_dense = _to_dense(X)
        first_model = next(iter(self.client_models.values()))
        proba_shape = first_model.predict_proba(X_dense).shape
        weighted_proba = np.zeros(proba_shape, dtype=float)

        for client_id, model in self.client_models.items():
            weight = float(self.client_weights.get(client_id, 0.0))
            if weight <= 0.0:
                continue
            weighted_proba += weight * model.predict_proba(X_dense)
        return weighted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)


class RoundBasedFederatedGB:
    """
    Single-machine, round-based federated-style simulation model for GB.

    This model stores round history and uses cumulative weighted soft voting
    over all round-trained local models. It is not standard FedAvg because it
    does not perform parameter averaging of a shared global model.
    """

    def __init__(
        self,
        ensemble_members: Sequence[Dict[str, Any]],
        final_member_weights: Dict[str, float],
        client_metadata: Sequence[Dict[str, Any]],
        client_weights: Dict[str, float],
        round_history: Sequence[Dict[str, Any]],
        federated_summary: Dict[str, Any],
        split_feature: str = "hours-per-week",
    ):
        if not ensemble_members:
            raise ValueError("ensemble_members must be non-empty")

        self.ensemble_members = list(ensemble_members)
        self.final_member_weights = dict(final_member_weights)
        self.client_metadata = [dict(item) for item in client_metadata]
        self.client_weights = dict(client_weights)
        self.round_history = [dict(item) for item in round_history]
        self.federated_summary = dict(federated_summary)
        self.split_feature = split_feature
        self.aggregation_method = federated_summary.get(
            "aggregation_method",
            "cumulative weighted soft voting",
        )

    def predict_proba(self, X):
        return _predict_proba_with_ensemble(
            X, self.ensemble_members, self.final_member_weights
        )

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)


def run_federated_style_gb(
    X_train,
    y_train,
    sensitive,
    raw_X_train,
    num_clients: int = 3,
    base_params: Dict[str, Any] | None = None,
    random_state: int = 42,
    split_feature: str = "hours-per-week",
) -> FederatedStyleGBModel:
    """
    High-level entry for one-shot federated-style non-IID simulation.
    """
    client_partitions, client_metadata = _build_client_partitions(
        X_train=X_train,
        y_train=y_train,
        sensitive=sensitive,
        raw_X_train=raw_X_train,
        num_clients=num_clients,
        split_feature=split_feature,
    )

    client_models: Dict[str, GradientBoostingClassifier] = {}
    for client_id, payload in client_partitions.items():
        if payload["metadata"]["sample_count"] == 0:
            continue
        client_models[client_id] = train_local_gradient_boosting(
            payload["X"],
            payload["y"],
            base_params=base_params,
            random_state=random_state,
        )

    if not client_models:
        raise ValueError("No client models were trained.")

    client_weights = compute_client_weights(client_metadata)
    return FederatedStyleGBModel(
        client_models=client_models,
        client_metadata=client_metadata,
        client_weights=client_weights,
        split_feature=split_feature,
    )


def run_round_based_federated_gb(
    X_train,
    y_train,
    sensitive,
    raw_X_train,
    X_eval=None,
    y_eval=None,
    sensitive_eval=None,
    rounds: int = 5,
    num_clients: int = 3,
    client_selection: str | int | float | Dict[str, Any] = "all",
    base_params: Dict[str, Any] | None = None,
    random_state: int = 42,
    split_feature: str = "hours-per-week",
    local_sample_rate: float = 0.8,
    round_decay: float = 0.9,
    fairness_reweighting: bool = True,
    reweighting_max_ratio: float = 4.0,
    fairness_aware_aggregation: bool = True,
    aggregation_dir_target: float = 0.8,
    aggregation_fairness_strength: float = 2.0,
    aggregation_min_factor: float = 0.05,
    aggregation_bonus_strength: float = 0.2,
    final_model_selection: str = "latest",
    selection_auc_tolerance: float = 0.01,
) -> RoundBasedFederatedGB:
    """
    High-level entry for single-machine round-based federated-style simulation.

    Per round:
    1) select clients
    2) train selected local GB models
    3) aggregate with cumulative weighted soft voting
    4) evaluate current global predictor
    5) append structured round log
    """
    if rounds <= 0:
        raise ValueError("rounds must be positive")

    client_partitions, client_metadata = _build_client_partitions(
        X_train=X_train,
        y_train=y_train,
        sensitive=sensitive,
        raw_X_train=raw_X_train,
        num_clients=num_clients,
        split_feature=split_feature,
    )
    available_clients = sorted(client_partitions.keys())
    base_client_weights = compute_client_weights(client_metadata)

    if X_eval is None or y_eval is None or sensitive_eval is None:
        X_eval = X_train
        y_eval = y_train
        sensitive_eval = sensitive

    round_base_params = dict(base_params or {})
    # Use stochastic GB defaults in round-based simulation to avoid
    # deterministic no-update behavior across rounds on identical local data.
    round_base_params.setdefault("subsample", 0.8)

    ensemble_members: List[Dict[str, Any]] = []
    round_history: List[Dict[str, Any]] = []
    final_aggregation_state: Dict[str, Any] | None = None

    for round_idx in range(1, int(rounds) + 1):
        selected_clients = select_clients_for_round(
            round_idx=round_idx,
            client_ids=available_clients,
            client_selection=client_selection,
            random_state=random_state,
        )
        round_models, training_snapshot = train_local_models_for_round(
            round_idx=round_idx,
            selected_clients=selected_clients,
            client_partitions=client_partitions,
            base_params=round_base_params,
            random_state=random_state,
            local_sample_rate=local_sample_rate,
            fairness_reweighting=fairness_reweighting,
            reweighting_max_ratio=reweighting_max_ratio,
        )
        if not round_models:
            continue

        aggregation_state = aggregate_round_models(
            round_idx=round_idx,
            ensemble_members=ensemble_members,
            round_models=round_models,
            base_client_weights=base_client_weights,
            round_decay=round_decay,
            client_training_snapshot=training_snapshot,
            fairness_aware_aggregation=fairness_aware_aggregation,
            aggregation_dir_target=aggregation_dir_target,
            aggregation_fairness_strength=aggregation_fairness_strength,
            aggregation_min_factor=aggregation_min_factor,
            aggregation_bonus_strength=aggregation_bonus_strength,
        )
        round_metrics = evaluate_round_global_model(
            X_eval=X_eval,
            y_eval=y_eval,
            sensitive_eval=sensitive_eval,
            aggregation_state=aggregation_state,
        )

        round_factor_by_client = dict(aggregation_state.get("round_factor_by_client", {}))
        selected_weight_denom = float(
            sum(
                float(base_client_weights.get(client_id, 0.0))
                * float(round_factor_by_client.get(client_id, 1.0))
                for client_id in selected_clients
            )
        )
        if selected_weight_denom > 0:
            round_client_weights = {
                client_id: float(
                    (
                        float(base_client_weights.get(client_id, 0.0))
                        * float(round_factor_by_client.get(client_id, 1.0))
                    )
                    / selected_weight_denom
                )
                for client_id in selected_clients
            }
        else:
            round_client_weights = {client_id: 0.0 for client_id in selected_clients}

        round_log = build_round_log(
            round_idx=round_idx,
            selected_clients=selected_clients,
            round_client_weights=round_client_weights,
            sample_count=int(sum(item.get("sample_count", 0) for item in training_snapshot)),
            round_metrics=round_metrics,
            client_training_snapshot=training_snapshot,
            aggregation_state=aggregation_state,
        )
        round_history.append(round_log)
        final_aggregation_state = aggregation_state

    if not ensemble_members or final_aggregation_state is None:
        raise ValueError("No round produced trainable client models.")

    deployment_round = int(round_history[-1]["round"])
    deployment_selection_note = "latest round"
    if final_model_selection == "best_dir":
        auc_values = [
            float(item.get("auc", np.nan))
            for item in round_history
            if np.isfinite(item.get("auc", np.nan))
        ]
        max_auc = float(np.max(auc_values)) if auc_values else np.nan
        if np.isfinite(max_auc):
            auc_floor = max_auc - max(0.0, float(selection_auc_tolerance))
            candidates = [
                item
                for item in round_history
                if float(item.get("auc", np.nan)) >= auc_floor
            ]
        else:
            candidates = list(round_history)

        if candidates:
            best_entry = max(
                candidates,
                key=lambda item: float(item.get("Disparate Impact Ratio (DIR)", np.nan)),
            )
            deployment_round = int(best_entry["round"])
            deployment_selection_note = (
                "best DIR round under AUC tolerance "
                f"(tolerance={float(selection_auc_tolerance):.4f})"
            )
        else:
            deployment_selection_note = "latest round fallback (no valid candidate)"
    elif final_model_selection != "latest":
        raise ValueError("final_model_selection must be 'latest' or 'best_dir'.")

    deployment_members = [
        member for member in ensemble_members if int(member["round"]) <= int(deployment_round)
    ]
    deployment_member_weights = _compute_round_member_weights(
        deployment_members, current_round=deployment_round, round_decay=round_decay
    )
    deployment_client_weights = _aggregate_weights_by_client(
        deployment_members, deployment_member_weights
    )

    deployed_round_log = next(
        (item for item in round_history if int(item["round"]) == int(deployment_round)),
        round_history[-1],
    )
    final_metrics = {
        key: deployed_round_log.get(key, np.nan)
        for key in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auc",
            "Demographic Parity (DP)",
            "Equal Opportunity (EO)",
            "Disparate Impact Ratio (DIR)",
        ]
    }

    federated_summary = {
        "mode": "single-machine round-based federated-style simulation",
        "split_feature": split_feature,
        "num_clients": len(client_metadata),
        "rounds_configured": int(rounds),
        "rounds_completed": int(len(round_history)),
        "client_selection": client_selection if isinstance(client_selection, str) else str(client_selection),
        "local_sample_rate": float(local_sample_rate),
        "round_decay": float(round_decay),
        "fairness_reweighting": bool(fairness_reweighting),
        "reweighting_max_ratio": float(reweighting_max_ratio),
        "fairness_aware_aggregation": bool(fairness_aware_aggregation),
        "aggregation_dir_target": float(aggregation_dir_target),
        "aggregation_fairness_strength": float(aggregation_fairness_strength),
        "aggregation_min_factor": float(aggregation_min_factor),
        "aggregation_bonus_strength": float(aggregation_bonus_strength),
        "aggregation_method": final_aggregation_state["aggregation_method"],
        "final_model_selection": final_model_selection,
        "selection_auc_tolerance": float(selection_auc_tolerance),
        "deployment_round": int(deployment_round),
        "deployment_selection_note": deployment_selection_note,
        "base_client_weights": dict(base_client_weights),
        "final_client_weights": dict(deployment_client_weights),
        "active_member_count": int(len(deployment_members)),
        "final_round_metrics": final_metrics,
        "note": (
            "This is a round-based federated-style simulation for non-IID collaboration "
            "on a single machine. It does not implement standard FedAvg parameter averaging."
        ),
        "degeneracy_guard": (
            "Configured with stochastic local training (GB subsample + local sampling) "
            "to avoid static round behavior when client data is unchanged."
        ),
    }

    return RoundBasedFederatedGB(
        ensemble_members=deployment_members,
        final_member_weights=deployment_member_weights,
        client_metadata=client_metadata,
        client_weights=deployment_client_weights,
        round_history=round_history,
        federated_summary=federated_summary,
        split_feature=split_feature,
    )


def build_round_based_federated_ablation_configs() -> List[Dict[str, Any]]:
    """
    Recommended minimal ablation suite for round-based federated-style simulation.

    Variants:
    - Plain round-based FL
    - Local reweighting only
    - Full fairness mechanisms with latest-round deployment
    - Full fairness mechanisms with best-DIR deployment
    """
    common = {
        "rounds": 24,
        "num_clients": 3,
        "client_selection": {"strategy": "fixed_count", "count": 2},
        "local_sample_rate": 1.0,
        "round_decay": 0.5,
        "reweighting_max_ratio": 20.0,
        "aggregation_dir_target": 0.95,
        "aggregation_fairness_strength": 7.0,
        "aggregation_min_factor": 0.0005,
        "aggregation_bonus_strength": 0.6,
        "selection_auc_tolerance": 0.015,
    }
    return [
        {
            "model_name": "RoundBasedFLPlain",
            "params": {
                **common,
                "fairness_reweighting": False,
                "fairness_aware_aggregation": False,
                "final_model_selection": "latest",
            },
        },
        {
            "model_name": "RoundBasedFLLocalReweight",
            "params": {
                **common,
                "fairness_reweighting": True,
                "fairness_aware_aggregation": False,
                "final_model_selection": "latest",
            },
        },
        {
            "model_name": "RoundBasedFLFullFairnessLatest",
            "params": {
                **common,
                "fairness_reweighting": True,
                "fairness_aware_aggregation": True,
                "final_model_selection": "latest",
            },
        },
        {
            "model_name": "RoundBasedFederatedGB",
            "params": {
                **common,
                "fairness_reweighting": True,
                "fairness_aware_aggregation": True,
                "final_model_selection": "best_dir",
            },
        },
    ]


def run_round_based_federated_ablations(
    X_train,
    y_train,
    sensitive,
    raw_X_train,
    X_eval=None,
    y_eval=None,
    sensitive_eval=None,
    base_params: Dict[str, Any] | None = None,
    random_state: int = 42,
    split_feature: str = "hours-per-week",
    ablation_configs: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, RoundBasedFederatedGB]:
    """
    Run a compact ablation suite for round-based federated-style simulation.
    """
    configs = list(ablation_configs or build_round_based_federated_ablation_configs())
    models: Dict[str, RoundBasedFederatedGB] = {}

    for config in configs:
        model_name = str(config.get("model_name", "RoundBasedFederatedGB"))
        round_params = dict(config.get("params", {}))
        models[model_name] = run_round_based_federated_gb(
            X_train=X_train,
            y_train=y_train,
            sensitive=sensitive,
            raw_X_train=raw_X_train,
            X_eval=X_eval,
            y_eval=y_eval,
            sensitive_eval=sensitive_eval,
            base_params=base_params,
            random_state=random_state,
            split_feature=split_feature,
            **round_params,
        )

    return models
