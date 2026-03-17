---
name: credit-fairness-audit
description: Audit and explain saved credit-model fairness artifacts for Adult, German, and similar tabular experiments. Use this skill when the user wants validation-led case analysis, fairness/performance trade-off summaries, federated-vs-centralized comparisons, or thesis-ready markdown/csv reporting from existing prediction and metrics artifacts without retraining models.
---

# Credit Fairness Audit

## Overview

This skill is an audit, explainability, and reporting layer for existing experiment outputs. It reads saved validation and test artifacts, selects representative validation cases, interprets fairness and performance metrics, and produces concise markdown/csv deliverables for thesis defense or course-paper presentation.

Use it for requests such as:
- Summarize the fairness audit for Adult or German model results.
- Generate representative validation cases and short explanations.
- Explain federated-style or round-based federated-style results without rerunning training.
- Write performance-fairness trade-off notes from saved artifacts.
- Package experiment outputs into a presentation-ready markdown bundle.

## Out Of Scope

Do not use this skill for:
- train/val/test splitting
- preprocessing pipelines
- model training
- federated training orchestration
- defining the main benchmark setup

Those responsibilities belong to the experiment code under `src/`, not to this skill.

## Required Inputs

Prefer existing artifacts over retraining.

Expected input families:
- split manifest under `results/artifacts/splits/`
- prediction artifacts under `results/artifacts/{dataset}/{model}/`
- summary tables under `results/` when available

Read `references/artifact-schema.md` only when you need the exact column schema, accepted metric aliases, or canonical path conventions. Keep `SKILL.md` focused on workflow and decision rules.

## Split-Aware Workflow

1. Confirm the manifest and prediction artifacts exist and are split-consistent.
2. Use `val` as the primary source for:
   - representative case selection
   - threshold and error analysis
   - subgroup interpretation
   - federated-vs-centralized trade-off narratives
3. Use `test` only as the locked source for final quoted metrics:
   - `accuracy`
   - `precision`
   - `recall`
   - `f1`
   - `auc`
   - `DP`
   - `EO`
   - `DIR`
4. Do not build the main story from handpicked test cases.
5. If both centralized and federated outputs exist, compare them as saved results; do not reframe the task as training work.

## Case Selection Guidance

Do not rely on pure random sampling.

Prefer deterministic validation cases such as:
- confident negative outcomes / high-risk rejections
- observations near the decision threshold
- representative records from sensitive groups
- prediction errors
- cases where federated and centralized models disagree materially

## Output Style

Outputs should be:
- clear and directly presentable
- professional and evidence-based
- useful for thesis defense and course-paper writing
- framed as an audit and explainability capability, not as a new fairness-learning algorithm

Match the user's requested language.

## Default Deliverables

Prefer a compact bundle with:
- `audit_summary.md`
- `selected_cases.csv`
- `case_01.md`, `case_02.md`, ...
- `tradeoff_notes.md`

## Output Bundle Convention

Unless the user asks for another location, write outputs to:
- `results/audit_bundle/{dataset}/{model}/`

Use fixed filenames:
- `audit_summary.md`
- `selected_cases.csv`
- `case_01.md`, `case_02.md`, ...
- `tradeoff_notes.md`

Interpretation rules:
- one bundle directory per dataset-model pair
- overwrite stale files in that bundle only when rerunning the same audit
- keep validation cases and locked test metrics in the same bundle so the report is presentation-ready


When a structured bundle is requested, use the bundled script:

```powershell
python .\skills\credit-fairness-audit\scripts\build_audit_bundle.py `
  --dataset adult `
  --model federated_style_gb `
  --baseline-model gradient_boosting `
  --summary-csv .\results\adult_federated_vs_centralized.csv `
  --output-dir .\results\audit_bundle\adult\federated_style_gb
```

The script defaults to reading `results/artifacts/` and will use validation artifacts for case selection while keeping test metrics as the locked citation source.

## Current Priority Scenario

The most important demo path in this repo is:
- dataset: `adult`
- models: `federated_style_gb`, `round_based_federated_gb`
- analysis focus: validation explainability
- comparison context: saved centralized baselines such as `gradient_boosting`

Keep the skill reusable for German and non-federated models as well.
