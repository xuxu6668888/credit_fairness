# Analysis Report

Generated: 2026-03-11 21:01:42
Datasets: german, adult

## Dataset: german

### Baseline Models

| Model                  | Acc    | F1     | AUC    | DP     | EO     | DIR    |
| ---------------------- | ------ | ------ | ------ | ------ | ------ | ------ |
| LogisticRegression     | 0.6750 | 0.7510 | 0.7450 | 0.3250 | 0.1026 | 0.5357 |
| RandomForest           | 0.7100 | 0.7899 | 0.7642 | 0.2500 | 0.1795 | 0.6667 |
| GradientBoosting       | 0.7400 | 0.8074 | 0.7544 | 0.1339 | 0.2564 | 0.8214 |
| Adversarial Fair Model | 0.6750 | 0.7510 | 0.7450 | 0.3250 | 0.1026 | 0.5357 |

### Post-processing / Optimization

| Model        | Method                       | Acc    | F1     | AUC    | DP     | EO     | DIR    |
| ------------ | ---------------------------- | ------ | ------ | ------ | ------ | ------ | ------ |
| RandomForest | threshold_optimization       | 0.7000 | 0.8235 | 0.7642 | 0.0000 | 0.0000 | 1.0000 |
| RandomForest | reject_option_classification | 0.6700 | 0.7708 | 0.7642 | 0.3929 | 0.2976 | 0.6071 |

## Dataset: adult

### Baseline Models

| Model                  | Acc    | F1     | AUC    | DP     | EO     | DIR    |
| ---------------------- | ------ | ------ | ------ | ------ | ------ | ------ |
| LogisticRegression     | 0.8210 | 0.6599 | 0.8884 | 0.1551 | 0.0654 | 0.5424 |
| RandomForest           | 0.8183 | 0.6659 | 0.8925 | 0.1559 | 0.0257 | 0.5629 |
| GradientBoosting       | 0.8482 | 0.6975 | 0.9118 | 0.1610 | 0.0326 | 0.4909 |
| Adversarial Fair Model | 0.8210 | 0.6599 | 0.8884 | 0.1551 | 0.0654 | 0.5424 |

### Post-processing / Optimization

| Model        | Method                       | Acc    | F1     | AUC    | DP     | EO     | DIR    |
| ------------ | ---------------------------- | ------ | ------ | ------ | ------ | ------ | ------ |
| RandomForest | threshold_optimization       | 0.8260 | 0.6081 | 0.8925 | 0.0008 | 0.2534 | 0.9960 |
| RandomForest | reject_option_classification | 0.7964 | 0.6261 | 0.8925 | 0.0228 | 0.2258 | 0.9288 |
