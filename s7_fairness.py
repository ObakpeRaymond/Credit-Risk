"""Stage 7 — Demographic fairness audit on the SMOTE XGBoost (Gap 4).

Reads:   outputs/cache/X_test, y_test, predictions.parquet, threshold.json
Writes:  outputs/tables/Table_4.12_{Primary,AtHalf}_Fairness_Subgroup_Metrics.csv
         outputs/tables/Table_4.13_{Primary,AtHalf}_Equal_Opportunity_Difference.csv
         outputs/figures/Figure_4.18_Fairness_Audit.png
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import fairness


def main() -> None:
    log = cache.setup_stage_logger("s7_fairness")
    log.info("Stage 7 — Demographic fairness audit")

    _, X_test, _, y_test = cache.load_split()
    preds = cache.load_predictions()
    thr = cache.load_threshold()
    primary_thr = thr["primary_thr"]

    test_df = X_test.copy()
    test_df["y_true"] = y_test.values
    test_df["proba"]  = preds["XGBoost__smote"].values

    for tag, t in [("Primary", primary_thr), ("AtHalf", 0.5)]:
        with cache.section(f"[Fairness] @ {t:.2f} ({tag})"):
            sub_df, eod_df = fairness.audit(test_df, threshold=t)
            sub_df.to_csv(cfg.TABLE_DIR /
                          f"Table_4.12_{tag}_Fairness_Subgroup_Metrics.csv")
            eod_df.to_csv(cfg.TABLE_DIR /
                          f"Table_4.13_{tag}_Equal_Opportunity_Difference.csv")
            log.info(f"\nSubgroup metrics @ {t:.2f}:\n" + sub_df.to_string())
            log.info(f"\nEOD @ {t:.2f}:\n" + eod_df.to_string())
            if tag == "Primary":
                fairness.fig_fairness(sub_df, eod_df, t)
                log.info("    Figure 4.18 written")

    log.info("Stage 7 ✓ complete")


if __name__ == "__main__":
    main()
