"""Demographic fairness audit: subgroup metrics + Equal Opportunity Difference (Gap 4)."""
from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)

from . import config as cfg


def _safe_metric(fn, *args, default=np.nan, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception:
        return default


def subgroup_row(df_sub: pd.DataFrame, label: str, threshold: float) -> dict:
    y_t = df_sub["y_true"].values
    pr  = df_sub["proba"].values
    y_p = (pr >= threshold).astype(int)
    if len(df_sub) == 0:
        return {"Subgroup": label, "N": 0}
    tp = int(((y_p == 1) & (y_t == 1)).sum())
    fp = int(((y_p == 1) & (y_t == 0)).sum())
    fn = int(((y_p == 0) & (y_t == 1)).sum())
    tn = int(((y_p == 0) & (y_t == 0)).sum())
    pos = tp + fn
    neg = tn + fp
    return {
        "Subgroup":      label,
        "N":             int(len(df_sub)),
        "Default %":     round(y_t.mean() * 100, 2),
        "Recall (TPR)":  round(tp / pos, 4) if pos else np.nan,
        "FPR":           round(fp / neg, 4) if neg else np.nan,
        "FNR":           round(fn / pos, 4) if pos else np.nan,
        "Precision":     round(_safe_metric(precision_score, y_t, y_p, zero_division=0), 4),
        "F1":            round(_safe_metric(f1_score, y_t, y_p, zero_division=0), 4),
        "AUC-ROC":       round(_safe_metric(roc_auc_score, y_t, pr), 4)
                          if len(np.unique(y_t)) > 1 else np.nan,
        "Brier":         round(_safe_metric(brier_score_loss, y_t, pr), 4),
        "Selection rate": round(y_p.mean(), 4),
    }


def audit(test_df: pd.DataFrame, threshold: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute subgroup metrics + EOD with bootstrap CIs at one threshold."""
    rows = [
        subgroup_row(test_df,                                 "Overall",        threshold),
        subgroup_row(test_df[test_df["SEX"] == 1],            "Male",           threshold),
        subgroup_row(test_df[test_df["SEX"] == 2],            "Female",         threshold),
        subgroup_row(test_df[test_df["AGE"] < 35],            "Younger (<35)",  threshold),
        subgroup_row(test_df[test_df["AGE"] >= 35],           "Older (≥35)",    threshold),
        subgroup_row(test_df[test_df["EDUCATION"].isin([1])], "Grad School",    threshold),
        subgroup_row(test_df[test_df["EDUCATION"].isin([2])], "University",     threshold),
        subgroup_row(test_df[test_df["EDUCATION"].isin([3])], "High School",    threshold),
    ]
    sub_df = pd.DataFrame(rows).set_index("Subgroup")

    # Equal Opportunity Difference — point estimate + bootstrap CI
    eod_rows = []
    for attr, m1, m2 in [
        ("Sex (Male vs Female)",          ("SEX", 1),       ("SEX", 2)),
        ("Age (Younger <35 vs Older ≥35)", ("AGE", "<35"),  ("AGE", ">=35")),
    ]:
        eod, lo, hi = bootstrap_eod(test_df, m1, m2, threshold,
                                    n_iter=cfg.N_BOOTSTRAP)
        eod_rows.append({
            "Protected attribute": attr,
            "Threshold": threshold,
            "EOD":       round(eod, 4),
            "95% CI lower": round(lo, 4),
            "95% CI upper": round(hi, 4),
            "Practically significant (>0.05)": eod > cfg.EOD_THRESHOLD,
        })
    eod_df = pd.DataFrame(eod_rows).set_index("Protected attribute")
    return sub_df, eod_df


def _mask(df, attr_spec):
    attr, val = attr_spec
    if attr == "AGE" and val == "<35":
        return df["AGE"] < 35
    if attr == "AGE" and val == ">=35":
        return df["AGE"] >= 35
    return df[attr] == val


def _tpr(df_sub, threshold):
    y_t = df_sub["y_true"].values
    pr  = df_sub["proba"].values
    if (y_t == 1).sum() == 0:
        return np.nan
    pred = (pr >= threshold).astype(int)
    return ((pred == 1) & (y_t == 1)).sum() / max((y_t == 1).sum(), 1)


def bootstrap_eod(test_df: pd.DataFrame, m1, m2, threshold: float,
                  n_iter: int = 1000) -> Tuple[float, float, float]:
    g1 = test_df[_mask(test_df, m1)]
    g2 = test_df[_mask(test_df, m2)]
    point_eod = abs(_tpr(g1, threshold) - _tpr(g2, threshold))

    rng = np.random.default_rng(cfg.RANDOM_SEED)
    boots = []
    n1, n2 = len(g1), len(g2)
    g1_arr = g1[["y_true", "proba"]].values
    g2_arr = g2[["y_true", "proba"]].values
    for _ in range(n_iter):
        s1 = g1_arr[rng.integers(0, n1, n1)]
        s2 = g2_arr[rng.integers(0, n2, n2)]
        sd1 = pd.DataFrame(s1, columns=["y_true", "proba"])
        sd2 = pd.DataFrame(s2, columns=["y_true", "proba"])
        boots.append(abs(_tpr(sd1, threshold) - _tpr(sd2, threshold)))
    boots = np.array(boots)
    return point_eod, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fig_fairness(sub_df: pd.DataFrame, eod_df: pd.DataFrame, threshold: float) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    pairs = [
        ("(a) Sex",  ["Male", "Female"],          eod_df.iloc[0]),
        ("(b) Age",  ["Younger (<35)", "Older (≥35)"], eod_df.iloc[1]),
    ]
    overall_tpr = sub_df.loc["Overall", "Recall (TPR)"]

    for ax, (title, groups, eod_row) in zip(axes, pairs):
        tprs = sub_df.loc[groups, "Recall (TPR)"].values
        ns   = sub_df.loc[groups, "N"].values
        bars = ax.bar(groups, tprs,
                      color=[cfg.PALETTE["Logistic Regression"], cfg.PALETTE["Random Forest"]],
                      edgecolor="white", width=0.45)
        for bar, v, n in zip(bars, tprs, ns):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{v:.3f}\n(n={n:,})", ha="center", fontsize=9, fontweight="bold")
        ax.axhline(overall_tpr, color="black", linestyle="--",
                   linewidth=1, label=f"Overall TPR = {overall_tpr:.3f}")
        eod_text = (f"EOD = {eod_row['EOD']:.4f}\n"
                    f"95% CI [{eod_row['95% CI lower']:.4f}, "
                    f"{eod_row['95% CI upper']:.4f}]")
        ax.text(0.02, 0.96, eod_text, transform=ax.transAxes,
                va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax.set_ylim(0, max(1.0, max(tprs) * 1.25))
        ax.set_ylabel("True Positive Rate (Recall on default class)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"Figure 4.18 — Demographic Fairness Audit at Cost-Optimal Threshold = {threshold:.2f}\n"
                 f"(bootstrap CI, n = {cfg.N_BOOTSTRAP:,})")
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.18_Fairness_Audit.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)
