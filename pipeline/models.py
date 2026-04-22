"""Model training: Logistic Regression, Random Forest, XGBoost.

All hyper-parameter searches use stratified 5-fold CV with SMOTE applied
*within each fold* via an ``imblearn`` Pipeline, ensuring no synthetic
minority instances ever leak into a validation slice (Chapter 3 §3.7).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as cfg

log = logging.getLogger("ch4")


# ----------------------------------------------------------------- DATA TYPES
NOMINAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]


@dataclass
class TrainedModel:
    name:         str
    pipeline:     ImbPipeline           # SMOTE + (preprocessor) + classifier
    best_params:  dict
    cv_auc:       float
    smote:        bool


# ----------------------------------------------------------------------- SPLIT
def stratified_split(X: pd.DataFrame, y: pd.Series
                     ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X, y, test_size=cfg.TEST_SIZE,
        stratify=y, random_state=cfg.RANDOM_SEED,
    )


# ----------------------------------------------------------- PIPELINE FACTORY
def _lr_preprocessor(numeric_features: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             NOMINAL_FEATURES),
        ],
        remainder="drop",
    )


def _build_pipeline(model_name: str, numeric_features: List[str],
                    use_smote: bool, neg_pos_ratio: float) -> ImbPipeline:
    steps = []
    if use_smote:
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=cfg.RANDOM_SEED)))

    if model_name == "Logistic Regression":
        steps.append(("pre", _lr_preprocessor(numeric_features)))
        clf = LogisticRegression(
            solver="liblinear", max_iter=2000, random_state=cfg.RANDOM_SEED,
            class_weight=None if use_smote else "balanced",
        )
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(
            random_state=cfg.RANDOM_SEED, n_jobs=1,
            class_weight=None if use_smote else "balanced",
        )
    elif model_name == "XGBoost":
        clf = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=cfg.RANDOM_SEED, n_jobs=1,
            scale_pos_weight=1.0 if use_smote else neg_pos_ratio,
        )
    else:
        raise ValueError(f"Unknown model {model_name}")

    steps.append(("clf", clf))
    return ImbPipeline(steps=steps)


# ------------------------------------------------------------ HYPER-PARAMS
_GRIDS = {
    "Logistic Regression": (cfg.LR_GRID,  cfg.N_ITER_LR),
    "Random Forest":       (cfg.RF_GRID,  cfg.N_ITER_RF),
    "XGBoost":             (cfg.XGB_GRID, cfg.N_ITER_XGB),
}


# ------------------------------------------------------------------ TRAINING
def train_one(name: str, X_train: pd.DataFrame, y_train: pd.Series,
              numeric_features: List[str], use_smote: bool) -> TrainedModel:
    tag = "SMOTE" if use_smote else "No-SMOTE"
    log.info(f"  Training {name} ({tag}) …")
    grid, n_iter = _GRIDS[name]
    neg_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    pipe = _build_pipeline(name, numeric_features, use_smote, neg_pos)
    cv = StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True,
                         random_state=cfg.RANDOM_SEED)
    search = RandomizedSearchCV(
        estimator=pipe, param_distributions=grid, n_iter=n_iter,
        scoring="roc_auc", cv=cv, n_jobs=2, random_state=cfg.RANDOM_SEED,
        verbose=0, refit=True,
    )
    search.fit(X_train, y_train)

    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    log.info(f"    ✓ {name} ({tag}) CV AUC = {search.best_score_:.4f}")

    return TrainedModel(
        name=name, pipeline=search.best_estimator_,
        best_params=best, cv_auc=float(search.best_score_),
        smote=use_smote,
    )


def train_all(X_train: pd.DataFrame, y_train: pd.Series
              ) -> Tuple[Dict[str, TrainedModel], Dict[str, TrainedModel]]:
    """Train SMOTE-within-fold and No-SMOTE variants of all three models."""
    numeric_features = [c for c in X_train.columns if c not in NOMINAL_FEATURES]

    smote_models: Dict[str, TrainedModel] = {}
    plain_models: Dict[str, TrainedModel] = {}
    for name in ("Logistic Regression", "Random Forest", "XGBoost"):
        smote_models[name] = train_one(name, X_train, y_train,
                                       numeric_features, use_smote=True)
        plain_models[name] = train_one(name, X_train, y_train,
                                       numeric_features, use_smote=False)

    return smote_models, plain_models


# ---------------------------------------------------------------- PERSISTENCE
def save_models(models: Dict[str, TrainedModel], suffix: str = "smote") -> None:
    for name, m in models.items():
        path = cfg.MODEL_DIR / f"{name.lower().replace(' ', '_')}_{suffix}.joblib"
        joblib.dump(m.pipeline, path)


def best_params_table(smote: Dict[str, TrainedModel],
                      plain: Dict[str, TrainedModel]) -> pd.DataFrame:
    rows = []
    for name in smote:
        rows.append({
            "Model": name, "Variant": "SMOTE",
            "CV AUC-ROC": round(smote[name].cv_auc, 4),
            "Best params": str(smote[name].best_params),
        })
        rows.append({
            "Model": name, "Variant": "No-SMOTE",
            "CV AUC-ROC": round(plain[name].cv_auc, 4),
            "Best params": str(plain[name].best_params),
        })
    return pd.DataFrame(rows)
