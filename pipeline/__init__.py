"""
Chapter 4 analytical pipeline package.

Modules
-------
config           Project paths, seeds, hyper-parameter grids, plotting style.
sql_utils        Lightweight ``.sql`` parser + SQLite helpers.
data_loader      CSV -> normalised SQLite warehouse + data-quality report.
preprocessing    Cleaning, recoding and behavioural feature engineering.
eda              Exploratory data-analysis figures (4.1 - 4.6).
models           Hyper-parameter search and final fits for LR / RF / XGB.
evaluation       Discrimination metrics, ROC, PR, confusion matrices.
calibration      Reliability diagrams, Brier scores, Platt scaling.
threshold        Cost-sensitive threshold optimisation and sensitivity sweep.
explainability   Global, local and stability SHAP analysis.
fairness         Sub-group metrics + Equal Opportunity Difference with CIs.
"""
