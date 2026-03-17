"""
Reporting helpers for federated-style experiments.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_parent_dir(output_path: str) -> None:
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _serialize_for_csv(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _set_zoomed_metric_ylim(
    ax,
    values: Iterable[float],
    hard_min: float = 0.0,
    hard_max: float = 1.0,
    min_span: float = 0.02,
    padding_ratio: float = 0.2,
) -> None:
    """
    Zoom metric axes around observed values so small round-to-round changes are visible.
    """
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        ax.set_ylim(hard_min, hard_max)
        return

    value_min = float(np.min(arr))
    value_max = float(np.max(arr))
    span = max(float(value_max - value_min), float(min_span))
    pad = max(span * float(padding_ratio), float(min_span) * 0.25)
    lower = max(float(hard_min), value_min - pad)
    upper = min(float(hard_max), value_max + pad)

    if upper - lower < float(min_span):
        center = 0.5 * (value_min + value_max)
        lower = max(float(hard_min), center - float(min_span) / 2.0)
        upper = min(float(hard_max), center + float(min_span) / 2.0)

    ax.set_ylim(lower, upper)


def export_client_metadata(
    client_metadata: Iterable[Dict[str, Any]],
    output_path: str = "results/adult_federated_clients.csv",
) -> pd.DataFrame:
    """
    Export client-level federated metadata to CSV.
    """
    rows = []
    for item in client_metadata:
        row = {key: _serialize_for_csv(value) for key, value in dict(item).items()}
        rows.append(row)

    df = pd.DataFrame(rows)
    _ensure_parent_dir(output_path)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def export_federated_comparison(
    rows: Iterable[Dict[str, Any]],
    output_path: str = "results/adult_federated_vs_centralized.csv",
) -> pd.DataFrame:
    """
    Export centralized-vs-federated comparison rows to CSV.
    """
    df = pd.DataFrame(list(rows))
    _ensure_parent_dir(output_path)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def _round_history_to_dataframe(
    round_history: Iterable[Dict[str, Any]],
    model_name: str = "RoundBasedFederatedGB",
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for item in round_history:
        payload = dict(item)
        rows.append(
            {
                "round": payload.get("round", np.nan),
                "model": model_name,
                "selected_clients": _serialize_for_csv(payload.get("selected_clients", [])),
                "client_weights": _serialize_for_csv(payload.get("client_weights", {})),
                "sample_count": payload.get("sample_count", np.nan),
                "accuracy": payload.get("accuracy", np.nan),
                "precision": payload.get("precision", np.nan),
                "recall": payload.get("recall", np.nan),
                "f1": payload.get("f1", np.nan),
                "auc": payload.get("auc", np.nan),
                "DP": payload.get("Demographic Parity (DP)", np.nan),
                "EO": payload.get("Equal Opportunity (EO)", np.nan),
                "DIR": payload.get("Disparate Impact Ratio (DIR)", np.nan),
            }
        )
    return pd.DataFrame(rows)


def export_federated_round_histories(
    round_histories: Dict[str, Iterable[Dict[str, Any]]],
    output_path: str = "results/adult_federated_round_history.csv",
) -> pd.DataFrame:
    """
    Export one combined CSV for multiple round-based federated histories.
    """
    frames = []
    for model_name, history in dict(round_histories).items():
        df_model = _round_history_to_dataframe(history, model_name=model_name)
        if not df_model.empty:
            frames.append(df_model)

    if not frames:
        raise ValueError("No round history records to export.")

    df = pd.concat(frames, ignore_index=True)
    _ensure_parent_dir(output_path)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def export_federated_round_history(
    round_history: Iterable[Dict[str, Any]],
    model_name: str = "RoundBasedFederatedGB",
    output_path: str = "results/adult_federated_round_history.csv",
) -> pd.DataFrame:
    """
    Export round-based federated history to CSV.
    """
    return export_federated_round_histories(
        {model_name: list(round_history)},
        output_path=output_path,
    )


def plot_federated_round_histories(
    round_histories: Dict[str, Iterable[Dict[str, Any]]],
    output_path: str = "charts/federated_round_history.png",
) -> str:
    """
    Plot combined round-history trends for multiple federated variants.
    """
    frames = []
    for model_name, history in dict(round_histories).items():
        df_model = _round_history_to_dataframe(history, model_name=model_name)
        if not df_model.empty:
            frames.append(df_model)

    if not frames:
        raise ValueError("No round history records provided for plotting.")

    df = pd.concat(frames, ignore_index=True).sort_values(["model", "round"])
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()

    series = [
        ("f1", "F1 over Rounds"),
        ("auc", "AUC over Rounds"),
        ("DP", "DP over Rounds"),
        ("DIR", "DIR over Rounds"),
    ]
    model_names = df["model"].drop_duplicates().tolist()
    cmap = plt.get_cmap("tab10")
    colors = {name: cmap(idx % 10) for idx, name in enumerate(model_names)}

    for ax, (col, title) in zip(axes, series):
        all_values = []
        for model_name in model_names:
            model_df = df[df["model"] == model_name].sort_values("round")
            x = model_df["round"].astype(int).values
            y = model_df[col].astype(float).values
            all_values.extend(y.tolist())
            ax.plot(
                x,
                y,
                color=colors[model_name],
                marker="o",
                linewidth=1.8,
                label=model_name,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Round")
        ax.set_ylabel(col)
        if col in ("f1", "auc"):
            min_span = 0.025 if col == "f1" else 0.01
            _set_zoomed_metric_ylim(
                ax,
                all_values,
                hard_min=0.0,
                hard_max=1.0,
                min_span=min_span,
                padding_ratio=0.25,
            )
        if col == "DIR":
            ax.axhline(0.8, color="#C44E52", linestyle="--", linewidth=1.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(3, len(model_names)), fontsize=8)
    fig.suptitle(
        "Round-based Federated-style Simulation Ablations (Single Machine)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    _ensure_parent_dir(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_federated_round_history(
    round_history: Iterable[Dict[str, Any]],
    model_name: str = "RoundBasedFederatedGB",
    output_path: str = "charts/federated_round_history.png",
) -> str:
    """
    Plot round-based federated-style simulation trends (2x2):
    - F1
    - AUC
    - DP
    - DIR
    """
    return plot_federated_round_histories(
        {model_name: list(round_history)},
        output_path=output_path,
    )


def plot_federated_comparison(
    rows: Iterable[Dict[str, Any]],
    output_path: str = "charts/federated_vs_centralized.png",
) -> str:
    """
    Plot a 2x2 comparison chart for:
    - F1
    - AUC
    - DP
    - DIR
    """
    df = pd.DataFrame(list(rows))
    if df.empty:
        raise ValueError("No comparison rows provided for plotting.")

    comparison_order = [
        "CentralizedGB",
        "FederatedStyleGB",
        "RoundBasedFLPlain",
        "RoundBasedFLLocalReweight",
        "RoundBasedFLFullFairnessLatest",
        "RoundBasedFederatedGB",
    ]
    filtered = df[df["model"].isin(comparison_order)].copy()
    if filtered.empty:
        raise ValueError(
            "Rows do not contain required federated comparison models."
        )

    order = [name for name in comparison_order if name in filtered["model"].unique()]
    filtered["model"] = pd.Categorical(filtered["model"], categories=order, ordered=True)
    filtered = filtered.sort_values("model")

    metrics = [
        ("f1", "F1", (0.0, 1.0)),
        ("auc", "AUC", (0.0, 1.0)),
        ("dp", "Demographic Parity (DP)", None),
        ("dir", "Disparate Impact Ratio (DIR)", None),
    ]

    colors = {
        "CentralizedGB": "#4E79A7",
        "FederatedStyleGB": "#F28E2B",
        "RoundBasedFLPlain": "#9C755F",
        "RoundBasedFLLocalReweight": "#EDC948",
        "RoundBasedFLFullFairnessLatest": "#E15759",
        "RoundBasedFederatedGB": "#59A14F",
    }

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, (col, title, ylim) in zip(axes, metrics):
        x = filtered["model"].astype(str).tolist()
        y = filtered[col].astype(float).tolist()
        bar_colors = [colors.get(name, "#999999") for name in x]
        bars = ax.bar(x, y, color=bar_colors, width=0.65)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25, labelsize=9)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if col == "dir":
            ax.axhline(0.8, color="#C44E52", linestyle="--", linewidth=1.2)

        for bar in bars:
            value = bar.get_height()
            offset = 0.01 if np.isfinite(value) else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + offset,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(
        "Centralized vs Federated-style Ablations",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _ensure_parent_dir(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_federated_comparison_rows(
    all_results: Dict[str, Dict[str, Any]],
    dataset_name: str = "adult",
) -> List[Dict[str, Any]]:
    """
    Build comparison rows from `main.py` style result dict.
    """
    dataset = all_results.get(dataset_name, {})
    metrics = dataset.get("metrics", {})
    fairness = dataset.get("fairness", {})

    alias_candidates = {
        "CentralizedGB": ["CentralizedGB", "GradientBoosting"],
        "FederatedStyleGB": ["FederatedStyleGB", "FederatedGB"],
        "RoundBasedFLPlain": ["RoundBasedFLPlain"],
        "RoundBasedFLLocalReweight": ["RoundBasedFLLocalReweight"],
        "RoundBasedFLFullFairnessLatest": ["RoundBasedFLFullFairnessLatest"],
        "RoundBasedFederatedGB": ["RoundBasedFederatedGB"],
    }

    rows: List[Dict[str, Any]] = []
    for display_name, candidates in alias_candidates.items():
        key = next(
            (
                candidate
                for candidate in candidates
                if candidate in metrics and candidate in fairness
            ),
            None,
        )
        if key is None:
            continue

        perf = metrics[key]
        fair = fairness[key]
        rows.append(
            {
                "dataset": dataset_name,
                "model": display_name,
                "accuracy": perf.get("accuracy", np.nan),
                "precision": perf.get("precision", np.nan),
                "recall": perf.get("recall", np.nan),
                "f1": perf.get("f1", np.nan),
                "auc": perf.get("auc", np.nan),
                "Demographic Parity (DP)": fair.get("Demographic Parity (DP)", np.nan),
                "Equal Opportunity (EO)": fair.get("Equal Opportunity (EO)", np.nan),
                "Disparate Impact Ratio (DIR)": fair.get("Disparate Impact Ratio (DIR)", np.nan),
                "dp": fair.get("Demographic Parity (DP)", np.nan),
                "eo": fair.get("Equal Opportunity (EO)", np.nan),
                "dir": fair.get("Disparate Impact Ratio (DIR)", np.nan),
            }
        )

    return rows
