"""Stage 8 — Collate headline results into JSON + Markdown summary.

Reads:   cv_results.json, predictions.parquet, threshold.json, y_test.parquet
Writes:  outputs/results_summary.json
         outputs/RESULTS_SUMMARY.md
"""
from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import evaluation


def main() -> None:
    log = cache.setup_stage_logger("s8_summary")
    log.info("Stage 8 — Final results summary")

    _, _, _, y_test = cache.load_split()
    preds = cache.load_predictions()
    cv = cache.load_cv_results()
    thr = cache.load_threshold()

    xgb_proba = preds["XGBoost__smote"].values
    primary_thr = thr["primary_thr"]
    primary_metrics = evaluation.metrics_at_threshold(y_test, xgb_proba, primary_thr)

    summary = {
        "best_model": "XGBoost (SMOTE within-fold)",
        "test_n": int(len(y_test)),
        "test_default_rate": round(float(y_test.mean()), 4),
        "metrics_at_0.5":   evaluation.metrics_at_threshold(y_test, xgb_proba, 0.5),
        "primary_cost_ratio": cfg.PRIMARY_COST,
        "primary_threshold":  primary_thr,
        "metrics_at_primary": primary_metrics,
        "best_params":        cv["XGBoost"]["smote"]["best_params"],
        "smote_cv_auc":       cv["XGBoost"]["smote"]["cv_auc"],
        "nosmote_cv_auc":     cv["XGBoost"]["nosmote"]["cv_auc"],
        "all_cv_aucs": {
            n: {"smote": cv[n]["smote"]["cv_auc"],
                "nosmote": cv[n]["nosmote"]["cv_auc"]}
            for n in ("Logistic Regression", "Random Forest", "XGBoost")
        },
    }
    (cfg.OUTPUT_DIR / "results_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))

    md = [f"# Chapter 4 — Results Summary\n",
          f"- **Best model:** {summary['best_model']}",
          f"- **Test-set size:** {summary['test_n']:,} "
          f"(default rate {summary['test_default_rate']*100:.2f}%)",
          f"- **CV AUC-ROC (5-fold, SMOTE within-fold):** {summary['smote_cv_auc']:.4f}",
          f"- **CV AUC-ROC (No-SMOTE comparison):** {summary['nosmote_cv_auc']:.4f}",
          f"- **Best XGBoost hyperparameters:** "
          f"`{json.dumps(summary['best_params'], default=str)}`\n",
          "## Test-set discrimination @ threshold 0.5",
          "| Metric | Value |\n|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary["metrics_at_0.5"].items()]
    md.append(f"\n## Test-set @ cost-optimal threshold ({primary_thr:.2f}, "
              f"FN:FP = {cfg.PRIMARY_COST}:1)")
    md.append("| Metric | Value |\n|---|---|")
    md += [f"| {k} | {v} |" for k, v in primary_metrics.items()]
    (cfg.OUTPUT_DIR / "RESULTS_SUMMARY.md").write_text("\n".join(md))

    log.info(json.dumps(summary, indent=2, default=str))
    log.info("Stage 8 ✓ complete  →  RESULTS_SUMMARY.md + results_summary.json")


if __name__ == "__main__":
    main()
