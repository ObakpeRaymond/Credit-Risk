"""Exploratory data-analysis figures for Chapter 4 (§4.4)."""
from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as cfg

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.titlesize": 12,
    "figure.titleweight": "bold",
    "savefig.bbox": "tight",
})


def _save(fig, name: str) -> str:
    path = cfg.FIG_DIR / name
    fig.savefig(path, dpi=cfg.DPI)
    plt.close(fig)
    return str(path)


# -------------------------------------------------------------- FIGURE 4.1
def fig_class_distribution(y: pd.Series) -> str:
    counts = y.value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    bars = axes[0].bar(["Non-Default (0)", "Default (1)"], counts.values,
                       color=[cfg.COLOUR_NONDEF, cfg.COLOUR_DEFAULT],
                       edgecolor="white", width=0.55)
    for bar, v in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + counts.max() * 0.01,
                     f"{v:,}\n({v / counts.sum() * 100:.1f}%)",
                     ha="center", va="bottom", fontsize=9)
    axes[0].set_title("(a) Class counts")
    axes[0].set_ylabel("Number of clients")

    axes[1].pie(counts.values, labels=["Non-Default", "Default"],
                colors=[cfg.COLOUR_NONDEF, cfg.COLOUR_DEFAULT],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("(b) Class proportion")

    fig.suptitle("Figure 4.1 — Outcome Class Distribution (UCI Credit Card Default)")
    return _save(fig, "Figure_4.1_Class_Distribution.png")


# -------------------------------------------------------------- FIGURE 4.2
def fig_demographics(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # AGE distribution by class
    ax = axes[0, 0]
    for label, colour, name in [(0, cfg.COLOUR_NONDEF, "Non-Default"),
                                (1, cfg.COLOUR_DEFAULT, "Default")]:
        ax.hist(df.loc[df[cfg.TARGET] == label, "AGE"], bins=30,
                alpha=0.65, color=colour, label=name, density=True,
                edgecolor="white")
    ax.set_title("(a) Age distribution by outcome")
    ax.set_xlabel("Age (years)"); ax.set_ylabel("Density")
    ax.legend()

    # SEX
    ax = axes[0, 1]
    sex_dr = df.groupby("SEX")[cfg.TARGET].agg(["count", "mean"]).reset_index()
    sex_dr["label"] = sex_dr["SEX"].map({1: "Male", 2: "Female"})
    bars = ax.bar(sex_dr["label"], sex_dr["mean"] * 100,
                  color=[cfg.PALETTE["Logistic Regression"], cfg.PALETTE["Random Forest"]],
                  edgecolor="white", width=0.45)
    for bar, n, m in zip(bars, sex_dr["count"], sex_dr["mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, m * 100 + 0.4,
                f"{m * 100:.1f}%\n(n={n:,})", ha="center", fontsize=9)
    ax.axhline(df[cfg.TARGET].mean() * 100, color="black", linestyle="--",
               linewidth=1, label="Overall rate")
    ax.set_title("(b) Default rate by sex")
    ax.set_ylabel("Default rate (%)")
    ax.legend()

    # EDUCATION
    ax = axes[1, 0]
    edu_map = {0: "Unknown", 1: "Grad School", 2: "University",
               3: "High School", 4: "Others"}
    edu_dr = df.groupby("EDUCATION")[cfg.TARGET].agg(["count", "mean"]).reset_index()
    edu_dr["label"] = edu_dr["EDUCATION"].map(edu_map)
    bars = ax.bar(edu_dr["label"], edu_dr["mean"] * 100,
                  color=cfg.PALETTE["Logistic Regression"], edgecolor="white")
    for bar, n, m in zip(bars, edu_dr["count"], edu_dr["mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, m * 100 + 0.4,
                f"{m * 100:.1f}%", ha="center", fontsize=8)
    ax.axhline(df[cfg.TARGET].mean() * 100, color="black", linestyle="--", linewidth=1)
    ax.set_title("(c) Default rate by education")
    ax.set_ylabel("Default rate (%)")
    ax.tick_params(axis="x", rotation=15)

    # MARRIAGE
    ax = axes[1, 1]
    mar_map = {0: "Unknown", 1: "Married", 2: "Single", 3: "Others"}
    mar_dr = df.groupby("MARRIAGE")[cfg.TARGET].agg(["count", "mean"]).reset_index()
    mar_dr["label"] = mar_dr["MARRIAGE"].map(mar_map)
    bars = ax.bar(mar_dr["label"], mar_dr["mean"] * 100,
                  color=cfg.PALETTE["Random Forest"], edgecolor="white")
    for bar, n, m in zip(bars, mar_dr["count"], mar_dr["mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, m * 100 + 0.4,
                f"{m * 100:.1f}%", ha="center", fontsize=9)
    ax.axhline(df[cfg.TARGET].mean() * 100, color="black", linestyle="--", linewidth=1)
    ax.set_title("(d) Default rate by marital status")
    ax.set_ylabel("Default rate (%)")

    fig.suptitle("Figure 4.2 — Demographic Characteristics and Default Risk")
    plt.tight_layout()
    return _save(fig, "Figure_4.2_Demographic_Distributions.png")


# -------------------------------------------------------------- FIGURE 4.3
def fig_pay_status(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    overall = df[cfg.TARGET].mean() * 100
    for ax, col in zip(axes.flat, cfg.PAY_COLS):
        agg = df.groupby(col)[cfg.TARGET].agg(["count", "mean"]).reset_index()
        bars = ax.bar(agg[col].astype(str), agg["mean"] * 100,
                      color=cfg.COLOUR_DEFAULT, edgecolor="white")
        ax2 = ax.twinx()
        ax2.plot(agg[col].astype(str), agg["count"], color=cfg.COLOUR_NEUTRAL,
                 marker="o", linewidth=1.2, label="N clients")
        ax2.set_ylabel("Number of clients", color=cfg.COLOUR_NEUTRAL, fontsize=8)
        ax2.tick_params(axis="y", labelcolor=cfg.COLOUR_NEUTRAL, labelsize=8)
        ax.axhline(overall, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{col}")
        ax.set_xlabel("Repayment status code")
        ax.set_ylabel("Default rate (%)")
        ax.set_ylim(0, max(80, agg["mean"].max() * 100 * 1.1))
    fig.suptitle("Figure 4.3 — Default Rate by Monthly Repayment Status (PAY_0–PAY_6)\n"
                 "Dashed line = overall default rate")
    plt.tight_layout()
    return _save(fig, "Figure_4.3_Default_Rate_by_PAY_Status.png")


# -------------------------------------------------------------- FIGURE 4.4
def fig_correlation_heatmap(df: pd.DataFrame) -> str:
    num = df.select_dtypes(include=[np.number])
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=False, cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, linewidths=0.3, ax=ax,
                cbar_kws={"shrink": 0.6, "label": "Pearson r"})
    ax.set_title("Figure 4.4 — Feature Correlation Matrix")
    plt.tight_layout()
    return _save(fig, "Figure_4.4_Correlation_Heatmap.png")


# -------------------------------------------------------------- FIGURE 4.5
def fig_limit_distribution(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, colour, name in [(0, cfg.COLOUR_NONDEF, "Non-Default"),
                                (1, cfg.COLOUR_DEFAULT, "Default")]:
        axes[0].hist(df.loc[df[cfg.TARGET] == label, "LIMIT_BAL"] / 1000,
                     bins=50, alpha=0.6, color=colour, label=name,
                     density=True, edgecolor="white")
    axes[0].set_title("(a) Credit limit distribution by outcome")
    axes[0].set_xlabel("Credit limit (thousand NT$)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(data=df, x=cfg.TARGET, y="LIMIT_BAL",
                hue=cfg.TARGET, palette=[cfg.COLOUR_NONDEF, cfg.COLOUR_DEFAULT],
                ax=axes[1], showfliers=False, legend=False)
    axes[1].set_title("(b) Credit limit by outcome (boxplot)")
    axes[1].set_xlabel("Default")
    axes[1].set_ylabel("Credit limit (NT$)")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Non-Default", "Default"])

    fig.suptitle("Figure 4.5 — Credit Limit and Default")
    plt.tight_layout()
    return _save(fig, "Figure_4.5_Credit_Limit.png")


# -------------------------------------------------------------- FIGURE 4.6
def fig_engineered_features(df: pd.DataFrame) -> str:
    feats = ["UTIL_MEAN", "UTIL_MAX", "PAY_RATIO_MEAN",
             "CONSECUTIVE_DELAY", "PAY_DETERIORATION", "BALANCE_TREND"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, f in zip(axes.flat, feats):
        for label, colour, name in [(0, cfg.COLOUR_NONDEF, "Non-Default"),
                                    (1, cfg.COLOUR_DEFAULT, "Default")]:
            data = df.loc[df[cfg.TARGET] == label, f]
            data = data.replace([np.inf, -np.inf], np.nan).dropna()
            # Use a sensible range to avoid extreme tails
            lo, hi = np.nanpercentile(data, [1, 99])
            data = data.clip(lo, hi)
            ax.hist(data, bins=40, alpha=0.6, color=colour, label=name,
                    density=True, edgecolor="white")
        ax.set_title(f)
        ax.set_xlabel(""); ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    fig.suptitle("Figure 4.6 — Engineered Features by Outcome (1st–99th percentile)")
    plt.tight_layout()
    return _save(fig, "Figure_4.6_Engineered_Features.png")


# -------------------------------------------------------------- TABLES
def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number])
    desc = num.describe().T
    desc["corr_with_default"] = num.corrwith(df[cfg.TARGET])
    return desc.round(4)


def run_all(df: pd.DataFrame, sql_aggs: Dict[str, pd.DataFrame],
            y: pd.Series) -> Dict[str, str]:
    """Build all EDA figures and persist tables. Return dict of figure paths."""
    paths = {
        "fig_4_1": fig_class_distribution(y),
        "fig_4_2": fig_demographics(df),
        "fig_4_3": fig_pay_status(df),
        "fig_4_4": fig_correlation_heatmap(df),
        "fig_4_5": fig_limit_distribution(df),
        "fig_4_6": fig_engineered_features(df),
    }

    desc = descriptive_stats(df)
    desc.to_csv(cfg.TABLE_DIR / "Table_4.1_Descriptive_Statistics.csv")

    # Persist SQL aggregates as Tables 4.2 a-f
    name_map = {
        "default_rate_overall":      "Table_4.2a_Default_Rate_Overall.csv",
        "default_rate_by_sex":       "Table_4.2b_Default_Rate_by_Sex.csv",
        "default_rate_by_education": "Table_4.2c_Default_Rate_by_Education.csv",
        "default_rate_by_marriage":  "Table_4.2d_Default_Rate_by_Marriage.csv",
        "default_rate_by_age_band":  "Table_4.2e_Default_Rate_by_Age_Band.csv",
        "default_rate_by_pay0":      "Table_4.2f_Default_Rate_by_PAY_0.csv",
        "limit_summary_by_default":  "Table_4.2g_Limit_Summary_by_Default.csv",
    }
    for k, fname in name_map.items():
        if k in sql_aggs:
            sql_aggs[k].to_csv(cfg.TABLE_DIR / fname, index=False)

    return paths
