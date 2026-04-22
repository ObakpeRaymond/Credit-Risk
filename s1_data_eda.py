"""Stage 1 — Build SQL warehouse, run EDA, split into train/test.

Reads:   src/data/UCI_Credit_Card.csv
Writes:  outputs/cache/X_{train,test}.parquet, y_{train,test}.parquet
         outputs/tables/Table_4.0..4.2*.csv
         outputs/figures/Figure_4.1..4.6*.png
"""
from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import data_loader, eda, models, preprocessing


def main() -> None:
    log = cache.setup_stage_logger("s1_data_eda")
    log.info("Stage 1 — Data + EDA + Train/Test Split")

    with cache.section("[1] SQL warehouse + data-quality checks"):
        conn = data_loader.build_warehouse()
        quality = data_loader.run_quality_checks(conn)
        quality.to_csv(cfg.TABLE_DIR / "Table_4.0_SQL_Quality_Report.csv")
        for k, v in quality["value"].items():
            log.info(f"    {k:35s}  {v}")

    with cache.section("[2] SQL aggregates + extract analytical dataset"):
        eda_aggs = data_loader.run_eda_aggregates(conn)
        analytical_raw = data_loader.extract_analytical_dataset(conn)
        conn.close()
        log.info(f"Analytical dataset shape: {analytical_raw.shape}")

    with cache.section("[3] Cleaning + feature engineering"):
        cleaned = preprocessing.clean(analytical_raw)
        engineered = preprocessing.engineer_features(cleaned)
        X, y = preprocessing.split_xy(engineered)
        log.info(f"Final feature matrix : {X.shape[0]:,} rows × {X.shape[1]} features")
        log.info(f"Default rate         : {y.mean() * 100:.2f}%")

    with cache.section("[4] EDA figures and tables"):
        for k, p in eda.run_all(engineered, eda_aggs, y).items():
            log.info(f"    {k} → {Path(p).name}")

    with cache.section("[5] Train/test split (80/20 stratified) → cache"):
        X_train, X_test, y_train, y_test = models.stratified_split(X, y)
        cache.save_split(X_train, X_test, y_train, y_test)
        log.info(f"    Train: {len(X_train):,} (default {y_train.mean()*100:.2f}%)")
        log.info(f"    Test : {len(X_test):,} (default {y_test.mean()*100:.2f}%)")
        log.info(f"    Cached → {cache.CACHE_DIR}")

    log.info("Stage 1 ✓ complete")


if __name__ == "__main__":
    main()
