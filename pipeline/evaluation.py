"""Discrimination metrics, ROC, PR and confusion-matrix figures."""
from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             auc, average_precision_score,
                             brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score,
                             roc_auc_score, roc_curve)

from . import config as cfg
from .models import TrainedModel


def predict_proba(model: TrainedModel, X) -> np.ndarray:
    return model.pipeline.predict_proba(X)[:, 1]


def metrics_at_threshold(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy":  round(accuracy_score(y_true, pred), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, pred, zero_division=0), 4),
        "F1":        round(f1_score(y_true, pred, zero_division=0), 4),
        "AUC-ROC":   round(roc_auc_score(y_true, proba), 4),
        "AUC-PR":    round(average_precision_score(y_true, proba), 4),
        "Brier":     round(brier_score_loss(y_true, proba), 4),
    }


def evaluate_models(models: Dict[str, TrainedModel], X_test, y_test,
                    threshold: float = 0.5) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    rows, probas = [], {}
    for name, m in models.items():
        p = predict_proba(m, X_test)
        probas[name] = p
        row = {"Model": name, "Threshold": threshold,
               **metrics_at_threshold(y_test, p, threshold)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model"), probas


# ------------------------------------------------------------------ FIGURES
def _save(fig, name: str) -> str:
    path = cfg.FIG_DIR / name
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def fig_roc_curves(probas: Dict[str, np.ndarray], y_test) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=cfg.PALETTE[name], linewidth=2,
                label=f"{name} (AUC = {a:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Figure 4.7 — ROC Curves")
    ax.legend(loc="lower right")
    return _save(fig, "Figure_4.7_ROC_Curves.png")


def fig_pr_curves(probas: Dict[str, np.ndarray], y_test) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    base = y_test.mean()
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        ax.plot(rec, prec, color=cfg.PALETTE[name], linewidth=2,
                label=f"{name} (AP = {ap:.4f})")
    ax.axhline(base, color="black", linestyle="--", linewidth=1,
               label=f"Baseline (default rate = {base:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Figure 4.8 — Precision–Recall Curves")
    ax.legend(loc="lower left")
    return _save(fig, "Figure_4.8_PR_Curves.png")


def fig_confusion_matrices(probas: Dict[str, np.ndarray], y_test,
                           threshold: float = 0.5) -> str:
    fig, axes = plt.subplots(1, len(probas), figsize=(5 * len(probas), 4.5))
    for ax, (name, p) in zip(np.atleast_1d(axes), probas.items()):
        cm = confusion_matrix(y_test, (p >= threshold).astype(int))
        disp = ConfusionMatrixDisplay(cm, display_labels=["Non-Default", "Default"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(f"{name}\n(threshold = {threshold:.2f})")
        for txt in ax.texts:
            txt.set_fontsize(11)
    fig.suptitle("Figure 4.9 — Confusion Matrices at Threshold 0.5")
    plt.tight_layout()
    return _save(fig, "Figure_4.9_Confusion_Matrices.png")


def fig_metric_comparison(metrics_smote: pd.DataFrame,
                          metrics_plain: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cols = ["Precision", "Recall", "F1", "AUC-ROC"]
    metrics_smote[cols].T.plot(
        kind="bar", ax=axes[0],
        color=[cfg.PALETTE[m] for m in metrics_smote.index],
        edgecolor="white", width=0.78,
    )
    axes[0].set_title("(a) SMOTE-trained models @ 0.5"); axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    rec_df = pd.DataFrame({
        "SMOTE":    metrics_smote["Recall"],
        "No-SMOTE": metrics_plain["Recall"],
    })
    rec_df.plot(kind="bar", ax=axes[1],
                color=[cfg.COLOUR_DEFAULT, cfg.COLOUR_NEUTRAL],
                edgecolor="white", width=0.6)
    axes[1].set_title("(b) Recall: SMOTE vs No-SMOTE")
    axes[1].set_ylim(0, 1.0); axes[1].set_ylabel("Recall (default class)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Figure 4.10 — Performance Comparison Across Models")
    plt.tight_layout()
    return _save(fig, "Figure_4.10_Performance_Comparison.png")
