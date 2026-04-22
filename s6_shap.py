"""Stage 6 — SHAP global / local / stability on the SMOTE XGBoost (Gap 3).

Reads:   outputs/cache/X_train, X_test, y_train, models/xgboost_smote.joblib,
         predictions.parquet
Writes:  outputs/tables/Table_4.10_SHAP_Feature_Importance.csv
         outputs/tables/Table_4.11_SHAP_Stability.csv
         outputs/figures/Figure_4.14..4.17*.png

This stage trains N_STABILITY_SEEDS extra XGBoost models for the stability
analysis, so it is the second-most-expensive stage after s2_train.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import explainability, models


def main() -> None:
    log = cache.setup_stage_logger("s6_shap")
    log.info("Stage 6 — SHAP global / local / stability")

    X_train, X_test, y_train, _y_test = cache.load_split()
    preds = cache.load_predictions()
    xgb_proba = preds["XGBoost__smote"].values

    cv = cache.load_cv_results()
    e = cv["XGBoost"]["smote"]
    xgb_pipe = cache.load_pipeline("XGBoost", "smote")
    xgb_model = models.TrainedModel(
        name="XGBoost", pipeline=xgb_pipe,
        best_params=e["best_params"], cv_auc=e["cv_auc"], smote=True)

    with cache.section("[SHAP] Global summary + bar chart"):
        sv, expected, feature_names = explainability.compute_shap(xgb_model, X_test)
        explainability.fig_shap_summary(sv, X_test, feature_names)

        importance = explainability.shap_importance_table(sv, feature_names)
        importance.to_csv(cfg.TABLE_DIR / "Table_4.10_SHAP_Feature_Importance.csv")
        explainability.fig_shap_bar(importance)
        log.info("    Figures 4.14 & 4.15 written")

    with cache.section("[SHAP] Local waterfalls (high / borderline / low)"):
        explainability.fig_local_waterfalls(xgb_model, X_test, xgb_proba)
        log.info("    Figure 4.16 written (3 cases)")

    with cache.section(f"[SHAP] Stability across {cfg.N_STABILITY_SEEDS} seeds (slow)"):
        stab_df = explainability.stability_analysis(
            best_params=e["best_params"],
            X_train=X_train, y_train=y_train, X_test=X_test,
            feature_names=feature_names,
            n_seeds=cfg.N_STABILITY_SEEDS, use_smote=True,
        )
        stab_df.to_csv(cfg.TABLE_DIR / "Table_4.11_SHAP_Stability.csv")
        log.info("\nSHAP stability (top 10):\n" + stab_df.head(10).to_string())
        explainability.fig_stability(stab_df, cfg.N_STABILITY_SEEDS)
        log.info("    Figure 4.17 written")

    log.info("Stage 6 ✓ complete")


if __name__ == "__main__":
    main()
