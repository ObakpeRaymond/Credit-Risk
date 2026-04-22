"""Chapter 4 end-to-end orchestrator.

Run from the ``src/`` folder:

    python run_chapter4.py

Produces:
    outputs/db/credit_risk.db          - SQLite warehouse
    outputs/figures/Figure_4.*.png     - All Chapter 4 figures
    outputs/tables/Table_4.*.csv       - All Chapter 4 tables
    outputs/models/*.joblib            - Persisted SMOTE/No-SMOTE pipelines
    outputs/logs/run_log.txt           - Full console log
    outputs/RESULTS_SUMMARY.md         - Headline results for the write-up
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

# Silence noisy warnings from pandas/numexpr/sklearn
warnings.filterwarnings("ignore")

from pipeline import config as cfg
from pipeline import (calibration, data_loader, eda, evaluation,
                      explainability, fairness, models, preprocessing, threshold)


# --------------------------------------------------------------------- LOGGING
def _setup_logging() -> logging.Logger:
    log_path = cfg.LOG_DIR / "run_log.txt"
    log_path.unlink(missing_ok=True)
    logger = logging.getLogger("ch4")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    sh.addFilter(lambda record: sys.stdout.flush() or True)
    fh = logging.FileHandler(log_path);     fh.setFormatter(fmt)
    logger.handlers = [sh, fh]
    return logger


log = _setup_logging()


@contextmanager
def section(title: str):
    log.info("")
    log.info("═" * 78)
    log.info(title)
    log.info("═" * 78)
    t0 = time.time()
    yield
    log.info(f"  ↳ done in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------- MAIN
def main() -> None:
    log.info("Chapter 4 pipeline — starting")
    log.info(f"Project root : {cfg.PROJECT_DIR}")
    log.info(f"Output root  : {cfg.OUTPUT_DIR}")
    log.info(f"Random seed  : {cfg.RANDOM_SEED}")

    # ─── 1. SQL warehouse + data quality ──────────────────────────────────
    with section("[1/9] Building SQL warehouse and running data-quality checks"):
        conn = data_loader.build_warehouse()
        quality = data_loader.run_quality_checks(conn)
        quality.to_csv(cfg.TABLE_DIR / "Table_4.0_SQL_Quality_Report.csv")
        log.info("Data-quality report (Table 4.0):")
        for k, v in quality["value"].items():
            log.info(f"    {k:35s}  {v}")

    # ─── 2. SQL aggregates + analytical extraction ────────────────────────
    with section("[2/9] Running SQL EDA aggregates and extracting analytical dataset"):
        eda_aggs = data_loader.run_eda_aggregates(conn)
        analytical_raw = data_loader.extract_analytical_dataset(conn)
        conn.close()
        log.info(f"Analytical dataset shape: {analytical_raw.shape}")

    # ─── 3. Cleaning + feature engineering ────────────────────────────────
    with section("[3/9] Cleaning data and engineering behavioural features"):
        cleaned = preprocessing.clean(analytical_raw)
        engineered = preprocessing.engineer_features(cleaned)
        X, y = preprocessing.split_xy(engineered)
        log.info(f"Final feature matrix : {X.shape[0]:,} rows × {X.shape[1]} features")
        log.info(f"Default rate         : {y.mean() * 100:.2f}%")

    # ─── 4. EDA figures and tables ────────────────────────────────────────
    with section("[4/9] Generating EDA figures and tables"):
        eda_paths = eda.run_all(engineered, eda_aggs, y)
        for k, p in eda_paths.items():
            log.info(f"    {k} → {Path(p).name}")

    # ─── 5. Train/test split + model training ────────────────────────────
    with section("[5/9] Train/test split (80/20 stratified)"):
        X_train, X_test, y_train, y_test = models.stratified_split(X, y)
        log.info(f"    Train: {len(X_train):,} (default {y_train.mean()*100:.2f}%)")
        log.info(f"    Test : {len(X_test):,} (default {y_test.mean()*100:.2f}%)")

    with section("[6/9] Training Logistic Regression / Random Forest / XGBoost "
                 "(SMOTE within-fold + No-SMOTE)"):
        trained, _ = models.train_all(X_train, y_train)
        models.save_models(trained, "weighted")

        params_table = models.best_params_table(trained, {})
        params_table.to_csv(cfg.TABLE_DIR / "Table_4.3_Best_Hyperparameters.csv",
                            index=False)
        log.info("Best hyper-parameters and CV AUC:")
        for _, r in params_table.iterrows():
            log.info(f"    {r['Model']:22s} CV-AUC={r['CV AUC-ROC']}")

    # ─── 7. Evaluation @ 0.5 ──────────────────────────────────────────────
    with section("[7/9] Test-set evaluation @ threshold 0.5"):
        metrics_tbl, probas = evaluation.evaluate_models(trained, X_test, y_test, 0.5)
        metrics_tbl.to_csv(cfg.TABLE_DIR / "Table_4.4_Metrics_at_0.5.csv")
        log.info("\nClass-weighted models @ 0.5:\n" + metrics_tbl.to_string())

        evaluation.fig_roc_curves(probas, y_test)
        evaluation.fig_pr_curves(probas, y_test)
        evaluation.fig_confusion_matrices(probas, y_test, 0.5)
        evaluation.fig_metric_comparison(metrics_tbl, None)

    # ─── 8. Calibration (Gap 1) ───────────────────────────────────────────
    with section("[8/9] Calibration assessment + Platt scaling (Gap 1)"):
        brier_tbl, raw_proba, cal_proba = calibration.calibrate_models(
            trained, X_train, y_train, X_test, y_test)
        brier_tbl.to_csv(cfg.TABLE_DIR / "Table_4.7_Brier_Scores.csv")
        log.info("\n" + brier_tbl.to_string())
        calibration.fig_reliability_diagrams(raw_proba, cal_proba, y_test)

    # ─── 9. Cost-sensitive threshold (Gap 2) ──────────────────────────────
    with section("[9/9a] Cost-sensitive threshold optimisation (Gap 2)"):
        xgb_proba = probas["XGBoost"]
        thr_tbl, optimal_thr, sweeps = threshold.sensitivity_table(y_test, xgb_proba)
        thr_tbl.to_csv(cfg.TABLE_DIR / "Table_4.8_Cost_Sensitive_Thresholds.csv")
        log.info("\n" + thr_tbl.to_string())
        primary_thr = optimal_thr[cfg.PRIMARY_COST]
        log.info(f"Primary (FN:FP = {cfg.PRIMARY_COST}:1) threshold → {primary_thr:.2f}")

        threshold.fig_threshold_sweep(sweeps[cfg.PRIMARY_COST], optimal_thr)
        threshold.fig_cost_curve(y_test, xgb_proba)

        # XGBoost @0.5 vs cost-optimal side-by-side
        xgb_at_05  = {"XGBoost @0.5": evaluation.metrics_at_threshold(y_test, xgb_proba, 0.5)}
        xgb_at_opt = {f"XGBoost @{primary_thr:.2f}":
                      evaluation.metrics_at_threshold(y_test, xgb_proba, primary_thr)}
        thr_compare = pd.DataFrame({**xgb_at_05, **xgb_at_opt}).T
        thr_compare.to_csv(cfg.TABLE_DIR / "Table_4.9_XGBoost_Threshold_Comparison.csv")

    # ─── 9b. SHAP global / local / stability (Gap 3) ──────────────────────
    with section("[9/9b] SHAP global, local and stability (Gap 3)"):
        sv, expected, feature_names = explainability.compute_shap(
            trained["XGBoost"], X_test)
        explainability.fig_shap_summary(sv, X_test, feature_names)

        importance = explainability.shap_importance_table(sv, feature_names)
        importance.to_csv(cfg.TABLE_DIR / "Table_4.10_SHAP_Feature_Importance.csv")
        explainability.fig_shap_bar(importance)

        explainability.fig_local_waterfalls(trained["XGBoost"], X_test, xgb_proba)

        log.info("Running SHAP stability across "
                 f"{cfg.N_STABILITY_SEEDS} seeds (this is the slowest step)…")
        best_params = trained["XGBoost"].best_params
        stab_df = explainability.stability_analysis(
            best_params=best_params,
            X_train=X_train, y_train=y_train, X_test=X_test,
            feature_names=feature_names,
            n_seeds=cfg.N_STABILITY_SEEDS, use_smote=False,
        )
        stab_df.to_csv(cfg.TABLE_DIR / "Table_4.11_SHAP_Stability.csv")
        log.info("\nSHAP stability (top 10):\n" + stab_df.head(10).to_string())
        explainability.fig_stability(stab_df, cfg.N_STABILITY_SEEDS)

    # ─── 9c. Fairness audit (Gap 4) ───────────────────────────────────────
    with section("[9/9c] Demographic fairness audit (Gap 4)"):
        test_df = X_test.copy()
        test_df["y_true"] = y_test.values
        test_df["proba"]  = xgb_proba

        # Audit at the cost-optimal threshold (primary) AND at 0.5
        for tag, thr in [("Primary", primary_thr), ("AtHalf", 0.5)]:
            sub_df, eod_df = fairness.audit(test_df, threshold=thr)
            sub_df.to_csv(cfg.TABLE_DIR /
                          f"Table_4.12_{tag}_Fairness_Subgroup_Metrics.csv")
            eod_df.to_csv(cfg.TABLE_DIR /
                          f"Table_4.13_{tag}_Equal_Opportunity_Difference.csv")
            log.info(f"\nSubgroup metrics @ threshold {thr:.2f}:\n" + sub_df.to_string())
            log.info(f"\nEOD @ threshold {thr:.2f}:\n" + eod_df.to_string())
            if tag == "Primary":
                fairness.fig_fairness(sub_df, eod_df, thr)

    # ─── Final summary ───────────────────────────────────────────────────
    with section("Final results summary"):
        primary_metrics = evaluation.metrics_at_threshold(y_test, xgb_proba, primary_thr)
        summary = {
            "best_model": "XGBoost (SMOTE within-fold)",
            "test_n": int(len(y_test)),
            "test_default_rate": round(float(y_test.mean()), 4),
            "metrics_at_0.5":  evaluation.metrics_at_threshold(y_test, xgb_proba, 0.5),
            "primary_cost_ratio": cfg.PRIMARY_COST,
            "primary_threshold": primary_thr,
            "metrics_at_primary": primary_metrics,
            "best_params": smote_models["XGBoost"].best_params,
            "smote_cv_auc": smote_models["XGBoost"].cv_auc,
        }
        (cfg.OUTPUT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2))

        md = []
        md.append(f"# Chapter 4 — Results Summary\n")
        md.append(f"- **Best model:** {summary['best_model']}")
        md.append(f"- **Test-set size:** {summary['test_n']:,} (default rate "
                  f"{summary['test_default_rate']*100:.2f}%)")
        md.append(f"- **CV AUC-ROC (5-fold, SMOTE within-fold):** "
                  f"{summary['smote_cv_auc']:.4f}")
        md.append(f"- **Best XGBoost hyper-parameters:** "
                  f"`{json.dumps(summary['best_params'])}`\n")
        md.append("## Test-set discrimination @ threshold 0.5")
        md.append("| Metric | Value |\n|---|---|")
        for k, v in summary["metrics_at_0.5"].items():
            md.append(f"| {k} | {v} |")
        md.append(f"\n## Test-set @ cost-optimal threshold "
                  f"({primary_thr:.2f}, FN:FP = {cfg.PRIMARY_COST}:1)")
        md.append("| Metric | Value |\n|---|---|")
        for k, v in primary_metrics.items():
            md.append(f"| {k} | {v} |")
        (cfg.OUTPUT_DIR / "RESULTS_SUMMARY.md").write_text("\n".join(md))
        log.info(json.dumps(summary, indent=2))

    log.info("\nALL OUTPUTS written under: " + str(cfg.OUTPUT_DIR))
    log.info("Pipeline complete ✓")


if __name__ == "__main__":
    main()
