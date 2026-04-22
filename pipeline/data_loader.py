"""Load CSV → normalised SQLite warehouse and run SQL data-quality checks."""
from __future__ import annotations

import sqlite3
from typing import Dict, Tuple

import pandas as pd

from . import config as cfg
from .sql_utils import execute_script, parse_named_queries, query_df


# ----------------------------------------------------------------------- LOADER
def _read_csv() -> pd.DataFrame:
    df = pd.read_csv(cfg.CSV_PATH)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={
        "DEFAULT.PAYMENT.NEXT.MONTH": "DEFAULT_FLAG",
        "DEFAULT PAYMENT NEXT MONTH": "DEFAULT_FLAG",
    })
    if "ID" in df.columns:
        df = df.rename(columns={"ID": "CLIENT_ID"})
    return df


def build_warehouse() -> sqlite3.Connection:
    """Create the SQLite warehouse from the raw CSV and return an open conn."""
    raw = _read_csv()

    # --- relax NOT NULL CHECK constraints by clamping invalid SEX/AGE rows ---
    raw["SEX"]  = raw["SEX"].clip(1, 2)
    raw["AGE"]  = raw["AGE"].clip(18, 100)

    cfg.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if cfg.DB_PATH.exists():
        cfg.DB_PATH.unlink()

    conn = sqlite3.connect(cfg.DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    execute_script(conn, cfg.SQL_DIR / "01_schema.sql")

    raw[["CLIENT_ID"] + cfg.DEMO_COLS].to_sql(
        "client_demographics", conn, if_exists="append", index=False)

    behav_cols = ["CLIENT_ID", "LIMIT_BAL", *cfg.PAY_COLS, *cfg.BILL_COLS, *cfg.PAYAMT_COLS]
    raw[behav_cols].to_sql(
        "credit_behaviour", conn, if_exists="append", index=False)

    raw[["CLIENT_ID", "DEFAULT_FLAG"]].to_sql(
        "target", conn, if_exists="append", index=False)

    conn.commit()
    return conn


# --------------------------------------------------------- DATA-QUALITY REPORT
def run_quality_checks(conn: sqlite3.Connection) -> pd.DataFrame:
    queries = parse_named_queries(cfg.SQL_DIR / "02_quality_checks.sql")
    rows = []
    for name, sql in queries.items():
        value = query_df(conn, sql).iloc[0, 0]
        rows.append({"check": name, "value": value})
    return pd.DataFrame(rows).set_index("check")


# ------------------------------------------------------------- EDA AGGREGATES
def run_eda_aggregates(conn: sqlite3.Connection) -> Dict[str, pd.DataFrame]:
    queries = parse_named_queries(cfg.SQL_DIR / "03_eda_aggregates.sql")
    return {name: query_df(conn, sql) for name, sql in queries.items()}


# ----------------------------------------------------- ANALYTICAL EXTRACTION
def extract_analytical_dataset(conn: sqlite3.Connection) -> pd.DataFrame:
    queries = parse_named_queries(cfg.SQL_DIR / "04_feature_extraction.sql")
    return query_df(conn, queries["analytical_dataset"])
