# Task definitions and the metric level they support

All rows: stratified 5-fold CV, threshold tuned on an inner validation split.

| task                                 |   accuracy |   precision |   recall |    f1 |   roc_auc |   roc_auc_std |   at_risk_rate |
|:-------------------------------------|-----------:|------------:|---------:|------:|----------:|--------------:|---------------:|
| A_fail_full/logistic                 |      0.714 |       0.414 |    0.765 | 0.537 |     0.796 |         0.004 |          0.216 |
| A_fail_full/random_forest            |      0.76  |       0.466 |    0.739 | 0.571 |     0.829 |         0.004 |          0.216 |
| A_fail_full/hgb                      |      0.769 |       0.482 |    0.716 | 0.573 |     0.833 |         0.005 |          0.216 |
| B_fail_withdrawn_full/logistic       |      0.928 |       0.961 |    0.9   | 0.93  |     0.978 |         0.001 |          0.528 |
| B_fail_withdrawn_full/random_forest  |      0.936 |       0.964 |    0.913 | 0.938 |     0.982 |         0     |          0.528 |
| B_fail_withdrawn_full/hgb            |      0.939 |       0.97  |    0.913 | 0.941 |     0.984 |         0     |          0.528 |
| C_fail_early/logistic                |      0.689 |       0.386 |    0.734 | 0.505 |     0.766 |         0.004 |          0.216 |
| C_fail_early/random_forest           |      0.737 |       0.433 |    0.689 | 0.531 |     0.79  |         0.004 |          0.216 |
| C_fail_early/hgb                     |      0.726 |       0.423 |    0.715 | 0.53  |     0.793 |         0.005 |          0.216 |
| D_fail_withdrawn_early/logistic      |      0.892 |       0.928 |    0.862 | 0.894 |     0.956 |         0.002 |          0.528 |
| D_fail_withdrawn_early/random_forest |      0.901 |       0.937 |    0.87  | 0.902 |     0.963 |         0.002 |          0.528 |
| D_fail_withdrawn_early/hgb           |      0.903 |       0.939 |    0.874 | 0.905 |     0.965 |         0.002 |          0.528 |
