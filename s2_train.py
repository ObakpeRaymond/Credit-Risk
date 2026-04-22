"""Stage 2 — Train (or salvage) the 6 model variants and cache predictions.

Reads:   outputs/cache/X_train.parquet, y_train.parquet, X_test.parquet
Writes:  outputs/cache/models/{name}_{smote|nosmote}.joblib   (6 files)
         outputs/cache/cv_results.json                        (cv_auc + best_params)
         outputs/cache/predictions.parquet                    (proba per (model,variant))
         outputs/tables/Table_4.3_Best_Hyperparameters.csv

Skips any (model, variant) combination already present in cv_results.json AND
on disk, so manual / partial salvage is supported.
"""
from __future__ import annotations

import time
import warnings
from typing import Dict, Tuple

import pandas as pd

warnings.filterwarnings("ignore")

from pipeline import cache, config as cfg
from pipeline import models


VARIANTS = ("smote", "nosmote")
NAMES    = ("Logistic Regression", "Random Forest", "XGBoost")


def _train_or_load(name: str, variant: str, X_train, y_train,
                   numeric_features, cv_results: dict
                   ) -> Tuple[object, dict, float]:
    """Return (pipeline, best_params, cv_auc), loading from cache if present."""
    log = cache.setup_stage_logger.__self__ if hasattr(
        cache.setup_stage_logger, "__self__") else None
    import logging
    log = logging.getLogger("ch4")

    use_smote = variant == "smote"
    cached_entry = cv_results.get(name, {}).get(variant)
    if cached_entry and cache.model_path(name, variant).exists():
        log.info(f"  ↪ {name} ({variant}) cached  CV AUC = "
                 f"{cached_entry['cv_auc']:.4f}  (skip)")
        pipe = cache.load_pipeline(name, variant)
        return pipe, cached_entry["best_params"], float(cached_entry["cv_auc"])

    t0 = time.time()
    tm = models.train_one(name, X_train, y_train, numeric_features,
                          use_smote=use_smote)
    cache.save_pipeline(name, variant, tm.pipeline)
    log.info(f"    ⏱ {time.time() - t0:.1f}s   (saved {cache.model_path(name, variant).name})")
    return tm.pipeline, tm.best_params, tm.cv_auc


def main() -> None:
    log = cache.setup_stage_logger("s2_train")
    log.info("Stage 2 — Train / salvage 6 model variants")

    X_train, X_test, y_train, _y_test = cache.load_split()
    numeric_features = [c for c in X_train.columns
                        if c not in models.NOMINAL_FEATURES]
    log.info(f"X_train: {X_train.shape}, y_train: {y_train.shape}")

    cv_results = cache.load_cv_results()

    pipelines: Dict[Tuple[str, str], object] = {}
    for name in NAMES:
        cv_results.setdefault(name, {})
        for variant in VARIANTS:
            with cache.section(f"[Train] {name} ({variant})"):
                pipe, best, auc = _train_or_load(
                    name, variant, X_train, y_train,
                    numeric_features, cv_results)
                cv_results[name][variant] = {
                    "cv_auc": float(auc),
                    "best_params": {k: v for k, v in best.items()},
                }
                pipelines[(name, variant)] = pipe
                cache.save_cv_results(cv_results)

    with cache.section("[Predict] Generate test-set probabilities for all 6 models"):
        preds = pd.DataFrame(index=X_test.index)
        for (name, variant), pipe in pipelines.items():
            col = f"{name}__{variant}"
            preds[col] = pipe.predict_proba(X_test)[:, 1]
            log.info(f"    ✓ {col}")
        cache.save_predictions(preds)

    with cache.section("[Table] Best hyperparameters → Table 4.3"):
        rows = []
        for name in NAMES:
            for variant in VARIANTS:
                e = cv_results[name][variant]
                rows.append({
                    "Model": name,
                    "Variant": "SMOTE" if variant == "smote" else "No-SMOTE",
                    "CV AUC-ROC": round(e["cv_auc"], 4),
                    "Best params": str(e["best_params"]),
                })
        params_table = pd.DataFrame(rows)
        params_table.to_csv(
            cfg.TABLE_DIR / "Table_4.3_Best_Hyperparameters.csv", index=False)
        log.info("\n" + params_table.to_string(index=False))

    log.info("Stage 2 ✓ complete")


if __name__ == "__main__":
    main()
