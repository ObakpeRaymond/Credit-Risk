"""Disk cache for pipeline stages: parquet, joblib, json under outputs/cache/.

Each stage script reads its inputs from this cache and writes its outputs
back to it, so any single stage can be re-run without redoing the previous
ones (e.g. avoid the 24-minute training every time).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from . import config as cfg

CACHE_DIR     = cfg.OUTPUT_DIR / "cache"
CACHE_MODELS  = CACHE_DIR / "models"
for _p in (CACHE_DIR, CACHE_MODELS):
    _p.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------- LOGGING
def setup_stage_logger(stage_name: str) -> logging.Logger:
    """One log file per stage, plus stdout. Truncates on each run."""
    log_path = cfg.LOG_DIR / f"{stage_name}.log"
    log_path.unlink(missing_ok=True)
    logger = logging.getLogger("ch4")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    sh.addFilter(lambda r: sys.stdout.flush() or True)
    fh = logging.FileHandler(log_path);     fh.setFormatter(fmt)
    logger.handlers = [sh, fh]
    logger.propagate = False
    return logger


@contextmanager
def section(title: str):
    log = logging.getLogger("ch4")
    log.info("")
    log.info("═" * 78)
    log.info(title)
    log.info("═" * 78)
    t0 = time.time()
    yield
    log.info(f"  ↳ done in {time.time() - t0:.1f}s")


# --------------------------------------------------------- TRAIN/TEST SPLIT
_X_TRAIN = CACHE_DIR / "X_train.parquet"
_X_TEST  = CACHE_DIR / "X_test.parquet"
_Y_TRAIN = CACHE_DIR / "y_train.parquet"
_Y_TEST  = CACHE_DIR / "y_test.parquet"


def save_split(X_train, X_test, y_train, y_test) -> None:
    X_train.to_parquet(_X_TRAIN)
    X_test.to_parquet(_X_TEST)
    y_train.to_frame("y").to_parquet(_Y_TRAIN)
    y_test.to_frame("y").to_parquet(_Y_TEST)


def load_split():
    _require([_X_TRAIN, _X_TEST, _Y_TRAIN, _Y_TEST], "s1_data_eda.py")
    X_train = pd.read_parquet(_X_TRAIN)
    X_test  = pd.read_parquet(_X_TEST)
    y_train = pd.read_parquet(_Y_TRAIN)["y"]
    y_test  = pd.read_parquet(_Y_TEST)["y"]
    return X_train, X_test, y_train, y_test


# --------------------------------------------------------------- CV RESULTS
_CV_RESULTS = CACHE_DIR / "cv_results.json"


def load_cv_results() -> dict:
    if _CV_RESULTS.exists():
        return json.loads(_CV_RESULTS.read_text())
    return {}


def save_cv_results(d: dict) -> None:
    _CV_RESULTS.write_text(json.dumps(d, indent=2, default=str))


# --------------------------------------------------------------- MODELS
def model_path(name: str, variant: str) -> Path:
    """variant = 'smote' or 'nosmote'."""
    slug = name.lower().replace(" ", "_")
    return CACHE_MODELS / f"{slug}_{variant}.joblib"


def save_pipeline(name: str, variant: str, pipeline) -> None:
    joblib.dump(pipeline, model_path(name, variant))


def load_pipeline(name: str, variant: str):
    p = model_path(name, variant)
    if not p.exists():
        raise FileNotFoundError(
            f"Cached model missing: {p.name}. Run s2_train.py first.")
    return joblib.load(p)


# --------------------------------------------------------------- PREDICTIONS
_PREDS = CACHE_DIR / "predictions.parquet"


def save_predictions(df: pd.DataFrame) -> None:
    df.to_parquet(_PREDS)


def load_predictions() -> pd.DataFrame:
    _require([_PREDS], "s2_train.py")
    return pd.read_parquet(_PREDS)


# --------------------------------------------------------------- THRESHOLD
_THRESHOLD = CACHE_DIR / "threshold.json"


def save_threshold(d: dict) -> None:
    _THRESHOLD.write_text(json.dumps(d, indent=2))


def load_threshold() -> dict:
    _require([_THRESHOLD], "s5_threshold.py")
    return json.loads(_THRESHOLD.read_text())


# --------------------------------------------------------------- HELPERS
def _require(paths, prev_stage: str) -> None:
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"Cache missing: {[p.name for p in missing]}. Run {prev_stage} first.")
