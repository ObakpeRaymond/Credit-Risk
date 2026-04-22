"""Cleaning, recoding and behavioural feature engineering (Chapter 3 §3.5)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from . import config as cfg


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules described in §3.3.2 and §3.5.1."""
    out = df.copy()

    # Drop the row identifier (no predictive value).
    out = out.drop(columns=["CLIENT_ID"], errors="ignore")

    # Recode undocumented categorical codes into an explicit Unknown bucket.
    out["EDUCATION"] = out["EDUCATION"].where(out["EDUCATION"].isin([1, 2, 3, 4]), 0)
    out["MARRIAGE"]  = out["MARRIAGE"].where(out["MARRIAGE"].isin([1, 2, 3]), 0)

    # Drop confirmed data-entry errors (LIMIT_BAL <= 0).
    out = out.loc[out["LIMIT_BAL"] > 0].reset_index(drop=True)

    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered behavioural features described in §3.5.2."""
    out = df.copy()

    # 1. Payment-behaviour trends -------------------------------------------
    out["PAY_DETERIORATION"] = out["PAY_0"] - out["PAY_5"]
    out["CONSECUTIVE_DELAY"] = (out[cfg.PAY_COLS] > 0).sum(axis=1)
    out["MAX_PAY_STATUS"]    = out[cfg.PAY_COLS].max(axis=1)
    out["MEAN_PAY_STATUS"]   = out[cfg.PAY_COLS].mean(axis=1)

    # 2. Credit-utilisation ratios ------------------------------------------
    limit = out["LIMIT_BAL"].replace(0, np.nan)
    util_cols: List[str] = []
    for i, bc in enumerate(cfg.BILL_COLS, 1):
        col = f"UTIL_{i}"
        out[col] = (out[bc] / limit).clip(lower=-2, upper=5)  # clip extreme outliers
        util_cols.append(col)
    out["UTIL_MEAN"] = out[util_cols].mean(axis=1)
    out["UTIL_MAX"]  = out[util_cols].max(axis=1)

    # Payment-to-bill ratios (avoid div/0; map to 1.0 = full payment).
    pay_ratio_cols: List[str] = []
    for i, (pc, bc) in enumerate(zip(cfg.PAYAMT_COLS, cfg.BILL_COLS), 1):
        col = f"PAY_RATIO_{i}"
        denom = out[bc].where(out[bc] != 0, np.nan)
        out[col] = (out[pc] / denom).fillna(1.0).clip(lower=-2, upper=5)
        pay_ratio_cols.append(col)
    out["PAY_RATIO_MEAN"] = out[pay_ratio_cols].mean(axis=1)

    # 3. Balance trend ------------------------------------------------------
    out["BALANCE_TREND"] = out[cfg.BILL_COLS[0]] - out[cfg.BILL_COLS[-1]]

    # Drop intermediate per-month columns to keep the matrix compact while
    # retaining the summary features and the raw inputs.
    out = out.drop(columns=util_cols + pay_ratio_cols)

    return out


def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    y = df[cfg.TARGET].astype(int)
    X = df.drop(columns=[cfg.TARGET])
    return X, y
