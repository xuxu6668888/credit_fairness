---
name: credit-fairness-1994-audit
description: Run a 1994-context fairness and performance audit on German Credit and Adult Income tabular datasets. Use this skill when the user asks to sample records, predict binary credit/income outcomes without leaking the label into features, compute DIR/DP/EO plus accuracy/precision/recall/AUC/F1, and generate SHAP-based compliant decline explanations as markdown files.
---

# Credit Fairness 1994 Audit Skill

## Overview

Use this skill to automate 100-sample fairness audits on both datasets and generate markdown decline explanations with SHAP-like attributions under `./SHAP-REPORT`.

## Workflow

1. Confirm the required files exist:
   - `./data/german_credit.csv`
   - `./data/adult_income.csv`
2. Run the bundled script:

```powershell
python .\skills\credit-fairness-1994-audit\scripts\audit_1994_fairness.py `
  --data-dir .\data `
  --output-dir .\SHAP-REPORT `
  --sample-size 100 `
  --seed 1994
```

3. Read generated outputs:
   - `./SHAP-REPORT/metrics_summary.csv`
   - `./SHAP-REPORT/metrics_summary.md`
   - `./SHAP-REPORT/shap_values_top5_per_dataset.csv`
   - `./SHAP-REPORT/report_index.csv`
   - `./SHAP-REPORT/{dataset}_case_*.md` (10 files total, 5 per dataset)

## What The Script Guarantees

- Sample exactly 100 records per dataset (or fewer if dataset has <100 rows).
- Train on non-sampled rows and evaluate on sampled rows to avoid label leakage.
- Do not use the final class label as an input feature.
- Compute fairness metrics: `DIR`, `DP`, `EO`.
- Compute performance metrics: `accuracy`, `precision`, `recall`, `AUC`, `F1`.
- Export SHAP-like per-feature contributions for 5 samples per dataset.
- Generate polite, compliance-aware decline explanations in Chinese.

## Compliance Guardrails

- Use protected attributes only for fairness monitoring, not direct decision rationale.
- Keep reason text factual, cautious, and actionable.
- Use 1994-context assumptions from `references/1994_context.md`.
