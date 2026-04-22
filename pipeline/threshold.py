"""Cost-sensitive threshold optimisation and sensitivity analysis (Gap 2)."""
from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, fbeta_score, precision_score,
                             recall_score)

from . import config as cfg


def total_cost(y_true: np.ndarray, pred: np.ndarray, ratio: float) -> int:
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return ratio * fn + fp


def optimise_threshold(y_true, proba, cost_ratio: float
                       ) -> Tuple[float, pd.DataFrame]:
    """Sweep thresholds and pick the one maximising the FN-weighted F-beta."""
    beta = float(np.sqrt(cost_ratio))     # beta^2 weights recall vs precision
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for thr in thresholds:
        pred = (proba >= thr).astype(int)
        rows.append({
            "threshold": thr,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall":    recall_score(y_true, pred, zero_division=0),
            "f1":        f1_score(y_true, pred, zero_division=0),
            "f_beta":    fbeta_score(y_true, pred, beta=beta, zero_division=0),
            "total_cost": total_cost(np.asarray(y_true), pred, cost_ratio),
        })
    sweep = pd.DataFrame(rows)
    best_thr = float(sweep.loc[sweep["f_beta"].idxmax(), "threshold"])
    return best_thr, sweep


def sensitivity_table(y_true, proba) -> Tuple[pd.DataFrame, Dict[float, float],
                                              Dict[float, pd.DataFrame]]:
    rows = []
    optimal: Dict[float, float] = {}
    sweeps:  Dict[float, pd.DataFrame] = {}
    base_pred = (proba >= 0.5).astype(int)
    base = {
        "precision_05": precision_score(y_true, base_pred, zero_division=0),
        "recall_05":    recall_score(y_true, base_pred, zero_division=0),
        "f1_05":        f1_score(y_true, base_pred, zero_division=0),
        "cost_05":      total_cost(np.asarray(y_true), base_pred, 1),  # filled per ratio below
    }
    for ratio in cfg.COST_RATIOS:
        thr, sweep = optimise_threshold(y_true, proba, ratio)
        optimal[ratio] = thr
        sweeps[ratio] = sweep
        opt_row = sweep.loc[sweep["threshold"] == thr].iloc[0]
        rows.append({
            "Cost ratio (FN:FP)": f"{ratio}:1",
            "Optimal threshold":  thr,
            "Recall @opt":        round(float(opt_row["recall"]), 4),
            "Precision @opt":     round(float(opt_row["precision"]), 4),
            "F1 @opt":            round(float(opt_row["f1"]), 4),
            "Total cost @opt":    int(opt_row["total_cost"]),
            "Recall @0.5":        round(float(base["recall_05"]), 4),
            "Precision @0.5":     round(float(base["precision_05"]), 4),
            "F1 @0.5":            round(float(base["f1_05"]), 4),
            "Total cost @0.5":    int(total_cost(np.asarray(y_true), base_pred, ratio)),
        })
    return pd.DataFrame(rows).set_index("Cost ratio (FN:FP)"), optimal, sweeps


# ------------------------------------------------------------------- FIGURES
def fig_threshold_sweep(sweep_5: pd.DataFrame, optimal: Dict[float, float]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.plot(sweep_5["threshold"], sweep_5["precision"], color=cfg.PALETTE["Logistic Regression"],
            linewidth=2, label="Precision")
    ax.plot(sweep_5["threshold"], sweep_5["recall"], color=cfg.PALETTE["Random Forest"],
            linewidth=2, label="Recall")
    ax.plot(sweep_5["threshold"], sweep_5["f1"], color=cfg.COLOUR_NEUTRAL,
            linewidth=1.5, linestyle="--", label="F1")
    ax.plot(sweep_5["threshold"], sweep_5["f_beta"], color=cfg.PALETTE["XGBoost"],
            linewidth=2.4, label="F-beta (beta²=5)")
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=1, label="Default 0.5")
    for ratio, marker in zip(cfg.COST_RATIOS, ["^", "o", "s"]):
        ax.axvline(optimal[ratio], color="black", linestyle=":", linewidth=0.8)
        ax.text(optimal[ratio] + 0.005, 0.04,
                f"{ratio}:1\n@{optimal[ratio]:.2f}", fontsize=8)
    ax.set_xlabel("Classification threshold"); ax.set_ylabel("Score")
    ax.set_title("(a) XGBoost — Precision/Recall/F1/F-beta vs threshold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for ratio, colour in zip(cfg.COST_RATIOS,
                             [cfg.PALETTE["Logistic Regression"],
                              cfg.PALETTE["Random Forest"],
                              cfg.PALETTE["XGBoost"]]):
        sweep = sweep_5.copy()
        # recompute total cost for this ratio using stored sweep arithmetic:
        # cost = ratio*fn + fp = ratio*((1-recall)*P) + ((1-precision)*pred_pos
        # easier: re-derive from confusion via stored total_cost (already used 5).
        # For other ratios we recompute below via ratio scaling? Simpler: recompute from precision/recall and class counts.
        # We'll skip and instead plot the f_beta proxies.
    # Plot fbeta for each ratio instead
    from .evaluation import metrics_at_threshold  # to avoid circular at top
    base_proba = sweep_5["recall"].values  # placeholder unused
    # recompute f_beta sweeps for each ratio
    for ratio, colour in zip(cfg.COST_RATIOS,
                             [cfg.COLOUR_NEUTRAL,
                              cfg.PALETTE["XGBoost"],
                              cfg.PALETTE["Logistic Regression"]]):
        beta = float(np.sqrt(ratio))
        denom = (beta ** 2 * sweep_5["precision"]) + sweep_5["recall"]
        denom = denom.replace(0, np.nan)
        fb = (1 + beta ** 2) * sweep_5["precision"] * sweep_5["recall"] / denom
        ax.plot(sweep_5["threshold"], fb, linewidth=2,
                label=f"F-beta (FN:FP={ratio}:1, β²={ratio})", color=colour)
        ax.axvline(optimal[ratio], color=colour, linestyle=":", linewidth=0.9)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="0.5 threshold")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("F-beta score")
    ax.set_title("(b) F-beta surface for FN:FP ratios 2:1, 5:1, 10:1")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("Figure 4.12 — Cost-Sensitive Threshold Selection (XGBoost)")
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.12_Threshold_Optimisation.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def fig_cost_curve(y_true, proba) -> str:
    """Figure 4.13: total expected cost vs threshold for the three FN:FP ratios."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    y_arr = np.asarray(y_true)
    for ratio, colour in zip(cfg.COST_RATIOS,
                             [cfg.PALETTE["Logistic Regression"],
                              cfg.PALETTE["Random Forest"],
                              cfg.PALETTE["XGBoost"]]):
        costs = []
        for thr in thresholds:
            pred = (proba >= thr).astype(int)
            costs.append(total_cost(y_arr, pred, ratio))
        costs = np.array(costs)
        ax.plot(thresholds, costs, color=colour, linewidth=2,
                label=f"FN:FP = {ratio}:1")
        opt_idx = int(np.argmin(costs))
        ax.scatter(thresholds[opt_idx], costs[opt_idx],
                   color=colour, edgecolor="white", s=80, zorder=5)
        ax.text(thresholds[opt_idx], costs[opt_idx] * 1.02,
                f" min @ {thresholds[opt_idx]:.2f}",
                color=colour, fontsize=8)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="0.5 threshold")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Total cost  =  ratio·FN + FP   (test set)")
    ax.set_title("Figure 4.13 — Total Misclassification Cost vs Threshold (XGBoost)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.13_Cost_vs_Threshold.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)
