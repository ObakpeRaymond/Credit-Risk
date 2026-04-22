# Chapter 4 — Results Summary

- **Best model:** XGBoost (SMOTE within-fold)
- **Test-set size:** 6,000 (default rate 22.12%)
- **CV AUC-ROC (5-fold, SMOTE within-fold):** 0.7741
- **CV AUC-ROC (No-SMOTE comparison):** 0.7872
- **Best XGBoost hyperparameters:** `{"learning_rate": 0.01, "max_depth": 7, "n_estimators": 200, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "min_child_weight": 3}`

## Test-set discrimination @ threshold 0.5
| Metric | Value |
|---|---|
| Accuracy | 0.7912 |
| Precision | 0.5289 |
| Recall | 0.5109 |
| F1 | 0.5197 |
| AUC-ROC | 0.7692 |
| AUC-PR | 0.5408 |
| Brier | 0.1578 |

## Test-set @ cost-optimal threshold (0.20, FN:FP = 5:1)
| Metric | Value |
|---|---|
| Accuracy | 0.4195 |
| Precision | 0.2664 |
| Recall | 0.9261 |
| F1 | 0.4137 |
| AUC-ROC | 0.7692 |
| AUC-PR | 0.5408 |
| Brier | 0.1578 |