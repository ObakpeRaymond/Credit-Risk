"""SHAP analysis: global summary, local waterfalls, stability across seeds (Gap 3)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from . import config as cfg
from .models import TrainedModel


# ------------------------------------------------------------ HELPER: PIPELINE
def _xgb_from_pipeline(pipeline) -> XGBClassifier:
    return pipeline.named_steps["clf"]


def _transform(pipeline, X):
    """Apply any preprocessing steps before the classifier (None for tree models)."""
    out = X
    for name, step in pipeline.steps[:-1]:
        if name == "smote":
            continue
        out = step.transform(out)
    return out


# ----------------------------------------------------- GLOBAL SHAP & BAR CHART
def compute_shap(model: TrainedModel, X_test) -> Tuple[np.ndarray, np.ndarray, list]:
    clf = _xgb_from_pipeline(model.pipeline)
    X_t = _transform(model.pipeline, X_test)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_t)
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)) and not np.isscalar(expected):
        expected = float(np.asarray(expected).ravel()[0])
    feature_names = list(X_test.columns)
    return sv, np.array([expected]), feature_names


def fig_shap_summary(sv: np.ndarray, X_test, feature_names) -> str:
    plt.figure(figsize=(10, 9))
    shap.summary_plot(sv, X_test, feature_names=feature_names,
                      plot_type="dot", show=False, max_display=20)
    fig = plt.gcf()
    fig.suptitle("Figure 4.14 — Global SHAP Summary (XGBoost, top 20 features)",
                 fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.14_SHAP_Global_Summary.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def shap_importance_table(sv: np.ndarray, feature_names) -> pd.DataFrame:
    mean_abs = np.abs(sv).mean(axis=0)
    df = pd.DataFrame({
        "Feature":     feature_names,
        "Mean |SHAP|": mean_abs.round(5),
    }).sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    return df.set_index("Rank")


def fig_shap_bar(importance_df: pd.DataFrame) -> str:
    top = importance_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.barh(top["Feature"], top["Mean |SHAP|"],
            color=cfg.PALETTE["XGBoost"], edgecolor="white")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Figure 4.15 — Top-20 Features by Mean |SHAP| (XGBoost)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.15_SHAP_Bar_Chart.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ------------------------------------------------------------ LOCAL WATERFALL
def fig_local_waterfalls(model: TrainedModel, X_test, proba: np.ndarray) -> Dict[str, str]:
    sv, expected, feature_names = compute_shap(model, X_test)
    cases = {
        "high_risk":   np.where(proba > 0.80)[0],
        "borderline":  np.where((proba >= 0.40) & (proba <= 0.60))[0],
        "low_risk":    np.where(proba < 0.10)[0],
    }
    paths: Dict[str, str] = {}
    for label, idxs in cases.items():
        if len(idxs) == 0:
            continue
        # pick the most extreme example within each band
        if label == "high_risk":
            idx = int(idxs[np.argmax(proba[idxs])])
        elif label == "low_risk":
            idx = int(idxs[np.argmin(proba[idxs])])
        else:
            idx = int(idxs[np.argmin(np.abs(proba[idxs] - 0.5))])

        fig = plt.figure(figsize=(11, 6))
        explanation = shap.Explanation(
            values=sv[idx],
            base_values=float(expected[0]),
            data=X_test.iloc[idx].values,
            feature_names=feature_names,
        )
        shap.waterfall_plot(explanation, max_display=14, show=False)
        plt.title(f"Figure 4.16 — Local SHAP waterfall ({label.replace('_', ' ').title()})\n"
                  f"Predicted P(default) = {proba[idx]:.3f}",
                  fontsize=10, fontweight="bold")
        plt.tight_layout()
        path = cfg.FIG_DIR / f"Figure_4.16_SHAP_Local_{label}.png"
        plt.gcf().savefig(path, dpi=cfg.DPI, bbox_inches="tight")
        plt.close()
        paths[label] = str(path)
    return paths


# ------------------------------------------------------------ STABILITY (10 seeds)
def stability_analysis(best_params: dict, X_train, y_train, X_test,
                       feature_names, n_seeds: int = cfg.N_STABILITY_SEEDS,
                       use_smote: bool = True) -> pd.DataFrame:
    from imblearn.over_sampling import SMOTE
    runs: List[np.ndarray] = []
    for seed in range(n_seeds):
        X_tr, y_tr = X_train, y_train
        if use_smote:
            X_tr, y_tr = SMOTE(k_neighbors=5, random_state=seed).fit_resample(X_train, y_train)
        clf = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=seed,
            **best_params,
        )
        clf.fit(X_tr, y_tr)
        sv = shap.TreeExplainer(clf).shap_values(X_test)
        runs.append(np.abs(sv).mean(axis=0))

    arr = np.vstack(runs)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)
    cv   = std / np.where(mean == 0, 1e-12, mean)
    df = pd.DataFrame({
        "Feature":   feature_names,
        "Mean SHAP": mean.round(5),
        "Std SHAP":  std.round(5),
        "CV":        cv.round(4),
        "Stable":    cv < cfg.STABILITY_CV_THRESHOLD,
    }).sort_values("Mean SHAP", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    return df.set_index("Rank")


def fig_stability(stab_df: pd.DataFrame, n_seeds: int) -> str:
    top = stab_df.head(20).iloc[::-1]
    colours = [cfg.PALETTE["Random Forest"] if s else cfg.PALETTE["XGBoost"]
               for s in top["Stable"]]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["Feature"], top["Mean SHAP"], xerr=top["Std SHAP"],
            color=colours, edgecolor="white", capsize=3)
    ax.set_xlabel(f"Mean |SHAP value|  ±  Std across {n_seeds} random seeds")
    ax.set_title(f"Figure 4.17 — SHAP Stability Across {n_seeds} XGBoost Seeds\n"
                 f"Green = stable (CV < {cfg.STABILITY_CV_THRESHOLD:g})  |  "
                 f"Red = unstable (CV ≥ {cfg.STABILITY_CV_THRESHOLD:g})")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = cfg.FIG_DIR / "Figure_4.17_SHAP_Stability.png"
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)
