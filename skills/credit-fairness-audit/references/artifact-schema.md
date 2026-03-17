# Artifact Schema

Load this reference only when you need exact file shapes or path conventions.

## Input path conventions

Canonical inputs:
- `results/artifacts/splits/{dataset}_split_manifest.csv`
- `results/artifacts/{dataset}/{model}/val_predictions.csv`
- `results/artifacts/{dataset}/{model}/test_predictions.csv`

Common summary tables:
- `results/fairness_comparison.csv`
- `results/{dataset}_federated_vs_centralized.csv`
- `results/{dataset}_federated_round_history.csv`

## Output bundle conventions

Default output directory:
- `results/audit_bundle/{dataset}/{model}/`

Expected files inside one bundle:
- `audit_summary.md`
- `selected_cases.csv`
- `case_01.md`, `case_02.md`, ...
- `tradeoff_notes.md`

## Split manifest schema

Required columns:
- `dataset`
- `row_id`
- `split`

## Prediction artifact schema

Required columns:
- `dataset`
- `model`
- `split`
- `row_id`
- `y_true`
- `y_pred`
- `y_proba`
- `sensitive_attr`

Optional context columns:
- dataset-specific raw fields used only for case narration, such as `hours-per-week`

## Summary table metric aliases

Expected identifiers:
- performance: `accuracy`, `precision`, `recall`, `f1`, `auc`
- demographic parity: `dp`, `DP`, `demographic_parity_difference`, `Demographic Parity (DP)`
- equal opportunity: `eo`, `EO`, `equal_opportunity_difference`, `Equal Opportunity (EO)`
- disparate impact ratio: `dir`, `DIR`, `disparate_impact_ratio`, `Disparate Impact Ratio (DIR)`

If a summary table also has a `method` column, prefer the `baseline` row unless the user explicitly asks for another post-processing method.
