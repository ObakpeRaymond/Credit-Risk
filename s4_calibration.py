"""Stage 4 — Calibration assessment + Platt scaling on the SMOTE models (Gap 1).

Reads:   outputs/cache/X_train, X_test, y_train, y_test, models/*_smote.joblib
Writes:  outputs/tables/Table_4.7_Brier_Scores.csv
         outputs/figures/Figure_4.11_Calibration_Reliability.png
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import calibration, models


NAMES = ("Logistic Regression", "Random Forest", "XGBoost")


def main() -> None:
    log = cache.setup_stage_logger("s4_calibration")
    log.info("Stage 4 — Calibration assessment (SMOTE models)")

    X_train, X_test, y_train, y_test = cache.load_split()

    smote_models = {}
    for name in NAMES:
        pipe = cache.load_pipeline(name, "smote")
        cv = cache.load_cv_results()
        e = cv.get(name, {}).get("smote", {"cv_auc": 0.0, "best_params": {}})
        smote_models[name] = models.TrainedModel(
            name=name, pipeline=pipe,
            best_params=e["best_params"], cv_auc=e["cv_auc"], smote=True)

    with cache.section("[Calibration] Brier + Platt scaling"):
        brier_tbl, raw, cal = calibration.calibrate_models(
            smote_models, X_train, y_train, X_test, y_test)
        brier_tbl.to_csv(cfg.TABLE_DIR / "Table_4.7_Brier_Scores.csv")
        log.info("\n" + brier_tbl.to_string())

    with cache.section("[Fig] Reliability diagrams"):
        calibration.fig_reliability_diagrams(raw, cal, y_test)
        log.info("    Figure 4.11 written")

    log.info("Stage 4 ✓ complete")


if __name__ == "__main__":
    main()
