"""Stage 5 — Cost-sensitive threshold optimisation on the SMOTE XGBoost (Gap 2).

Reads:   outputs/cache/predictions.parquet, y_test.parquet
Writes:  outputs/cache/threshold.json
         outputs/tables/Table_4.8_Cost_Sensitive_Thresholds.csv
         outputs/tables/Table_4.9_XGBoost_Threshold_Comparison.csv
         outputs/figures/Figure_4.12_Threshold_Optimisation.png
         outputs/figures/Figure_4.13_Cost_vs_Threshold.png
"""
from __future__ import annotations

import warnings
import pandas as pd

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import evaluation, threshold


def main() -> None:
    log = cache.setup_stage_logger("s5_threshold")
    log.info("Stage 5 — Cost-sensitive threshold optimisation")

    _, _, _, y_test = cache.load_split()
    preds = cache.load_predictions()
    xgb_proba = preds["XGBoost__smote"].values

    with cache.section("[Threshold] Cost sensitivity (FN:FP = 2,5,10)"):
        thr_tbl, optimal_thr, sweeps = threshold.sensitivity_table(y_test, xgb_proba)
        thr_tbl.to_csv(cfg.TABLE_DIR / "Table_4.8_Cost_Sensitive_Thresholds.csv")
        log.info("\n" + thr_tbl.to_string())
        primary_thr = optimal_thr[cfg.PRIMARY_COST]
        log.info(f"Primary (FN:FP = {cfg.PRIMARY_COST}:1) threshold → {primary_thr:.2f}")

        cache.save_threshold({
            "primary_cost": cfg.PRIMARY_COST,
            "primary_thr": float(primary_thr),
            "all_optimal": {str(k): float(v) for k, v in optimal_thr.items()},
        })

    with cache.section("[Figs] Threshold sweep + cost curve"):
        threshold.fig_threshold_sweep(sweeps[cfg.PRIMARY_COST], optimal_thr)
        threshold.fig_cost_curve(y_test, xgb_proba)
        log.info("    Figures 4.12 & 4.13 written")

    with cache.section("[Table] XGBoost @0.5 vs cost-optimal"):
        xgb_at_05  = {"XGBoost @0.5":
                      evaluation.metrics_at_threshold(y_test, xgb_proba, 0.5)}
        xgb_at_opt = {f"XGBoost @{primary_thr:.2f}":
                      evaluation.metrics_at_threshold(y_test, xgb_proba, primary_thr)}
        thr_compare = pd.DataFrame({**xgb_at_05, **xgb_at_opt}).T
        thr_compare.to_csv(cfg.TABLE_DIR / "Table_4.9_XGBoost_Threshold_Comparison.csv")
        log.info("\n" + thr_compare.to_string())

    log.info("Stage 5 ✓ complete")


if __name__ == "__main__":
    main()
