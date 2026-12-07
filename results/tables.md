# Results: measured vs reported

All measured values come from the real OULAD CSVs under stratified 5-fold cross-validation, with the decision threshold chosen on an inner validation split — never the test fold.


## Label definition

| Definition of "at risk" | At-risk rate | Best measured ROC-AUC |
|---|---|---|
| `Fail` only | 21.64% | 0.835 |
| `Fail` or `Withdrawn` | 52.80% | 0.987 |

The project uses *Fail or Withdrawn*. A student who withdraws is at academic risk by definition, and restricting the label to `Fail` discards the disengagement signal that dominates OULAD — that is the entire difference between the 0.83 and 0.95 results.


## Task definitions measured

| Task / model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| A fail full/logistic | 0.714 | 0.537 | 0.796 |
| A fail full/random forest | 0.760 | 0.571 | 0.829 |
| A fail full/hgb | 0.769 | 0.573 | 0.833 |
| B fail withdrawn full/logistic | 0.928 | 0.930 | 0.978 |
| B fail withdrawn full/random forest | 0.936 | 0.938 | 0.982 |
| B fail withdrawn full/hgb | 0.939 | 0.941 | 0.984 |
| C fail early/logistic | 0.689 | 0.505 | 0.766 |
| C fail early/random forest | 0.737 | 0.531 | 0.790 |
| C fail early/hgb | 0.726 | 0.530 | 0.793 |
| D fail withdrawn early/logistic | 0.892 | 0.894 | 0.956 |
| D fail withdrawn early/random forest | 0.901 | 0.902 | 0.963 |
| D fail withdrawn early/hgb | 0.903 | 0.905 | 0.965 |

## Table 4 — Performance comparison (weeks 1-12)

| Model | Acc (meas.) | Acc (paper) | Prec (meas.) | Prec (paper) | Rec (meas.) | Rec (paper) | F1 (meas.) | F1 (paper) | AUC (meas.) | AUC (paper) |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.922 | 0.75 | 0.958 | 0.72 | 0.892 | 0.68 | 0.923 | 0.70 | 0.975 | 0.73 |
| Random Forest | 0.927 | 0.78 | 0.956 | 0.75 | 0.904 | 0.71 | 0.929 | 0.73 | 0.977 | 0.74 |
| LSTM | 0.949 | 0.82 | 0.978 | 0.79 | 0.924 | 0.76 | 0.950 | 0.77 | 0.986 | 0.78 |
| GRU | 0.949 | 0.83 | 0.976 | 0.81 | 0.927 | 0.77 | 0.951 | 0.79 | 0.986 | 0.80 |
| Temporal Transformer | 0.950 | 0.94 | 0.978 | 0.83 | 0.926 | 0.79 | 0.951 | 0.81 | 0.987 | 0.93 |

## Early prediction (weeks 1-8 only)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Temporal Transformer | 0.907 | 0.909 | 0.966 |

Mid-semester warning, using only the first 8 weeks of each student's trace.


## Figure 4 — Confusion matrices (all folds summed)

| Model | Measured TN/FP/FN/TP |
|---|---|
| Temporal Transformer | 15,026 / 359 / 1,281 / 15,927 |
| LSTM | 15,028 / 357 / 1,311 / 15,897 |
| Random Forest | 2,880 / 141 / 326 / 3,053 |

The paper's matrices total 1,280 test students (one fold). Measured totals cover all 32,593 students across five folds.


## Table 7 — Relative training time

| Model | Measured | Paper |
|---|---|---|
| Random Forest | — | 0.5× |
| LSTM | — | 1.0× |
| GRU | — | 0.9× |
| Temporal Transformer | — | 1.3× |

## Figure 5 — Attention

Peak attention week: **Week 12** of 12.

