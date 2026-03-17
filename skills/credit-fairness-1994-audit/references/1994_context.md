# 1994 Context Notes

## Dataset Background

- `german_credit.csv`: UCI German Credit-style snapshot with 1,000 rows, typically used for binary credit-risk modeling (`good` / `bad`) and fairness diagnostics.
- `adult_income.csv`: UCI Adult (Census Income) style snapshot with 1994 census attributes, commonly used for binary income threshold modeling (`>50K` / `<=50K`).

## 1994 Policy Assumption Used in This Skill

- Treat income-related capacity as a mitigating factor for repayment risk.
- Treat frequent credit inquiry signals as risk-raising indicators in manual review workflows.
- Keep explanations compliant and non-discriminatory:
  - Do not directly justify decisions with protected attributes.
  - Use protected attributes only for fairness monitoring metrics (DIR/DP/EO).
  - Frame adverse-action style explanations in neutral, polite language and suggest actionable remediation.

## Metric Definitions

- `DIR`: min group positive prediction rate / max group positive prediction rate.
- `DP`: max minus min group positive prediction rate.
- `EO`: max minus min group true-positive rate.
- Performance metrics: `accuracy`, `precision`, `recall`, `AUC`, `F1`.

