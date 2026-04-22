"""Centralised project configuration: paths, seeds, model grids, palette."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- PROJECT PATHS
SRC_DIR        = Path(__file__).resolve().parent.parent
PROJECT_DIR    = SRC_DIR.parent
DATA_DIR       = SRC_DIR / "data"
SQL_DIR        = SRC_DIR / "sql"
OUTPUT_DIR     = SRC_DIR / "outputs"
FIG_DIR        = OUTPUT_DIR / "figures"
TABLE_DIR      = OUTPUT_DIR / "tables"
MODEL_DIR      = OUTPUT_DIR / "models"
DB_DIR         = OUTPUT_DIR / "db"
LOG_DIR        = OUTPUT_DIR / "logs"

CSV_PATH       = DATA_DIR / "UCI_Credit_Card.csv"
DB_PATH        = DB_DIR   / "credit_risk.db"

for _p in (OUTPUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, DB_DIR, LOG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------- REPRODUCIBILITY
RANDOM_SEED    = 42

# -------------------------------------------------------------- TARGET / SCHEMA
TARGET         = "DEFAULT_PAYMENT_NEXT_MONTH"
DEMO_COLS      = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
PAY_COLS       = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS      = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS    = [f"PAY_AMT{i}"  for i in range(1, 7)]

# --------------------------------------------------------------- TRAIN / TEST
TEST_SIZE      = 0.20
CV_FOLDS       = 5

# ------------------------------------------------------- HYPER-PARAMETER GRIDS
LR_GRID = {
    "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    "clf__penalty": ["l2"],
}

RF_GRID = {
    "clf__n_estimators":      [200, 300],
    "clf__max_depth":         [10, 20, None],
    "clf__max_features":      ["sqrt", "log2"],
    "clf__min_samples_split": [2, 5],
}

XGB_GRID = {
    "clf__learning_rate":    [0.01, 0.05, 0.1],
    "clf__max_depth":        [3, 5, 7],
    "clf__n_estimators":     [200, 300],
    "clf__subsample":        [0.8, 1.0],
    "clf__colsample_bytree": [0.8, 1.0],
    "clf__reg_lambda":       [1.0, 5.0],
    "clf__min_child_weight": [1, 3],
}

N_ITER_LR      = 5
N_ITER_RF      = 50
N_ITER_XGB     = 50

# --------------------------------------------------------------- COST FRAMEWORK
COST_RATIOS    = [2, 5, 10]      # FN : FP cost ratios for sensitivity analysis
PRIMARY_COST   = 5

# --------------------------------------------------------------- SHAP STABILITY
N_STABILITY_SEEDS = 10
STABILITY_CV_THRESHOLD = 0.10

# --------------------------------------------------------------- FAIRNESS
N_BOOTSTRAP    = 1000
EOD_THRESHOLD  = 0.05

# --------------------------------------------------------------- PLOTTING STYLE
PALETTE = {
    "Logistic Regression": "#1F77B4",
    "Random Forest":       "#2CA02C",
    "XGBoost":             "#D62728",
}
COLOUR_NEUTRAL  = "#546E7A"
COLOUR_DEFAULT  = "#D62728"
COLOUR_NONDEF   = "#90A4AE"
COLOUR_HIGHLIGHT = "#FF9800"

DPI            = 180
