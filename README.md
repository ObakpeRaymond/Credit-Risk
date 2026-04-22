# Chapter 4 Pipeline — Loan Default Prediction

A modular, reproducible implementation of the methodology from Chapter 3.

## Layout

```
src/
├── data/UCI_Credit_Card.csv          ← raw dataset
├── sql/                              ← all SQL is kept separate from Python
│   ├── 01_schema.sql                 ← normalised SQLite schema (3 tables + FKs)
│   ├── 02_quality_checks.sql         ← named data-quality validation queries
│   ├── 03_eda_aggregates.sql         ← named EDA aggregate queries
│   └── 04_feature_extraction.sql     ← master JOIN producing the analytical set
├── pipeline/
│   ├── config.py                     ← paths, seeds, hyper-parameter grids
│   ├── sql_utils.py                  ← `:name`-annotated SQL parser
│   ├── data_loader.py                ← CSV → SQLite, runs quality checks + EDA SQL
│   ├── preprocessing.py              ← cleaning + behavioural feature engineering
│   ├── eda.py                        ← Figures 4.1 – 4.6
│   ├── models.py                     ← LR / RF / XGB pipelines, SMOTE within-fold
│   ├── evaluation.py                 ← Figures 4.7 – 4.10 + metric tables
│   ├── calibration.py                ← Figure 4.11 + Table 4.7 (Gap 1)
│   ├── threshold.py                  ← Figures 4.12 – 4.13 + Tables 4.8/4.9 (Gap 2)
│   ├── explainability.py             ← Figures 4.14 – 4.17 + Tables 4.10/4.11 (Gap 3)
│   └── fairness.py                   ← Figure 4.18 + Tables 4.12/4.13 (Gap 4)
├── run_chapter4.py                   ← orchestrator
└── outputs/                          ← created on first run
    ├── db/credit_risk.db
    ├── figures/Figure_4.*.png        (≈ 18 figures)
    ├── tables/Table_4.*.csv          (≈ 18 tables)
    ├── models/*.joblib
    ├── logs/run_log.txt
    ├── results_summary.json
    └── RESULTS_SUMMARY.md
```

## How to run

```bash
cd src
python run_chapter4.py
```

The orchestrator covers the nine stages described in Chapter 3:

1. Build the normalised SQLite warehouse (3 tables + FKs).
2. Run SQL data-quality checks → Table 4.0.
3. Execute SQL EDA aggregate queries → Tables 4.2a–g.
4. Pull the analytical dataset via the master JOIN → Python.
5. Cleaning and engineered features (PAY trends, utilisation, payment ratios,
   balance trend) → Figures 4.1–4.6.
6. Stratified 80/20 split.
7. Hyper-parameter search for LR / RF / XGB with SMOTE applied **inside each
   CV fold** via an `imblearn` Pipeline. No-SMOTE variants trained for
   comparison.
8. Test-set evaluation @ 0.5 → Figures 4.7–4.10, Tables 4.4–4.6.
9. **Gap analyses:**
   - Calibration + Platt scaling → Figure 4.11, Table 4.7 (Gap 1)
   - Cost-sensitive thresholds, sensitivity 2:1 / 5:1 / 10:1 → Figures 4.12–4.13, Tables 4.8–4.9 (Gap 2)
   - SHAP global / local / 10-seed stability → Figures 4.14–4.17, Tables 4.10–4.11 (Gap 3)
   - Equal Opportunity Difference with bootstrap CIs across sex and age →
     Figure 4.18, Tables 4.12–4.13 (Gap 4)

A consolidated headline `RESULTS_SUMMARY.md` and `results_summary.json` are
written alongside the figures and tables for easy import into the thesis.
