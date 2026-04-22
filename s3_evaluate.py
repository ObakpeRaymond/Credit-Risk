"""Stage 3 — Evaluate cached predictions @ threshold 0.5 (fast).

Reads:   outputs/cache/predictions.parquet, y_test.parquet
Writes:  outputs/tables/Table_4.4_Metrics_SMOTE_at_0.5.csv
         outputs/tables/Table_4.5_Metrics_NoSMOTE_at_0.5.csv
         outputs/tables/Table_4.6_SMOTE_Impact.csv
         outputs/figures/Figure_4.7_ROC_Curves.png ... 4.10
"""
from __future__ import annotations

import warnings
import pandas as pd

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import evaluation


NAMES = ("Logistic Regression", "Random Forest", "XGBoost")


def _metrics_df(preds: pd.DataFrame, y_test, variant: str) -> pd.DataFrame:
    rows = []
    for name in NAMES:
        p = preds[f"{name}__{variant}"].values
        rows.append({"Model": name, "Threshold": 0.5,
                     **evaluation.metrics_at_threshold(y_test, p, 0.5)})
    return pd.DataFrame(rows).set_index("Model")


def _proba_dict(preds: pd.DataFrame, variant: str) -> dict:
    return {name: preds[f"{name}__{variant}"].values for name in NAMES}


def main() -> None:
    log = cache.setup_stage_logger("s3_evaluate")
    log.info("Stage 3 — Test-set evaluation @ 0.5")

    _, _, _, y_test = cache.load_split()
    preds = cache.load_predictions()

    with cache.section("[Eval] Discrimination metrics @ 0.5"):
        m_smote = _metrics_df(preds, y_test, "smote")
        m_plain = _metrics_df(preds, y_test, "nosmote")
        m_smote.to_csv(cfg.TABLE_DIR / "Table_4.4_Metrics_SMOTE_at_0.5.csv")
        m_plain.to_csv(cfg.TABLE_DIR / "Table_4.5_Metrics_NoSMOTE_at_0.5.csv")
        log.info("\nSMOTE @0.5:\n" + m_smote.to_string())
        log.info("\nNo-SMOTE @0.5:\n" + m_plain.to_string())

        impact_cols = ["Recall", "Precision", "F1", "AUC-ROC", "Brier"]
        impact = (m_smote[impact_cols].add_suffix(" (SMOTE)")
                  .join(m_plain[impact_cols].add_suffix(" (No-SMOTE)")))
        impact.to_csv(cfg.TABLE_DIR / "Table_4.6_SMOTE_Impact.csv")

    with cache.section("[Figs] ROC / PR / Confusion / Comparison"):
        probas_smote = _proba_dict(preds, "smote")
        evaluation.fig_roc_curves(probas_smote, y_test)
        evaluation.fig_pr_curves(probas_smote, y_test)
        evaluation.fig_confusion_matrices(probas_smote, y_test, 0.5)
        evaluation.fig_metric_comparison(m_smote, m_plain)
        log.info("    Figures 4.7–4.10 written")

    log.info("Stage 3 ✓ complete")


if __name__ == "__main__":
    main()
