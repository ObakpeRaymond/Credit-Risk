"""Calibration assessment + Platt-scaling recalibration (Gap 1)."""
from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from . import config as cfg
from .models import TrainedModel


def _platt_scale(proba_train: np.ndarray, y_train: np.ndarray,
                 proba_test: np.ndarray) -> np.ndarray:
    """Fit a 1-D logistic regression on training probabilities (Platt scaling)."""
    lr = LogisticRegression(solver="lbfgs")
    lr.fit(proba_train.reshape(-1, 1), y_train)
    return lr.predict_proba(proba_test.reshape(-1, 1))[:, 1]


def calibrate_models(models: Dict[str, TrainedModel],
                     X_train, y_train, X_test, y_test
                     ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray],
                                Dict[str, np.ndarray]]:
    """Return (Brier table, raw probas, Platt-recalibrated probas) for all models."""
    rows = []
    raw, calibrated = {}, {}

    # Hold out a 20% calibration slice from the training data for Platt.
    X_tr2, X_cal, y_tr2, y_cal = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train,
        random_state=cfg.RANDOM_SEED,
    )

    for name, m in models.items():
        proba_test_raw = m.pipeline.predict_proba(X_test)[:, 1]
        bs_before = brier_score_loss(y_test, proba_test_raw)

        proba_cal_train = m.pipeline.predict_proba(X_cal)[:, 1]
        proba_test_cal  = _platt_scale(proba_cal_train, y_cal.values,
                                       proba_test_raw)
        bs_after = brier_score_loss(y_test, proba_test_cal)

        rows.append({
            "Model":            name,
            "Brier (raw)":      round(bs_before, 4),
            "Brier (Platt)":    round(bs_after, 4),
            "Improvement":      round(bs_before - bs_after, 4),
            "Improvement (%)":  round((bs_before - bs_after) / bs_before * 100, 2),
        })
        raw[name] = proba_test_raw
        calibrated[name] = proba_test_cal

    return pd.DataFrame(rows).set_index("Model"), raw, calibrated


def fig_reliability_diagrams(raw: Dict[str, np.ndarray],
                             calibrated: Dict[str, np.ndarray],
                             y_test) -> str:
    n = len(raw)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (name, proba) in zip(axes, raw.items()):
        frac_raw, mean_raw = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        frac_cal, mean_cal = calibration_curve(y_test, calibrated[name], n_bins=10, strategy="quantile")

        bs_r = brier_score_loss(y_test, proba)
        bs_c = brier_score_loss(y_test, calibrated[name])

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
        ax.plot(mean_raw, frac_raw, "o-", color=cfg.PALETTE[name],
                label=f"Raw (Brier={bs_r:.4f})", linewidth=2, markersize=6)
        ax.plot(mean_cal, frac_cal, "s--", color=cfg.COLOUR_NEUTRAL,
                label=f"Platt-scaled (Brier={bs_c:.4f})", linewidth=1.5, markersize=5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed default rate")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Figure 4.11 — Reliability Diagrams (Probability Calibration)")
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.11_Calibration_Reliability.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)
