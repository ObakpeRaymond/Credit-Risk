"""SQL utilities: parse multi-block ``.sql`` files into named queries."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


_NAME_RE = re.compile(r"^\s*--\s*:name\s+(\w+)\s*$", re.MULTILINE)


def parse_named_queries(sql_path: Path) -> Dict[str, str]:
    """Parse ``-- :name foo`` annotated SQL blocks into a dict of statements."""
    text = Path(sql_path).read_text()
    parts = _NAME_RE.split(text)
    queries: Dict[str, str] = {}
    if len(parts) <= 1:
        return queries
    # parts[0] is preamble (ignored). Then alternating name, body, name, body...
    for i in range(1, len(parts), 2):
        name, body = parts[i].strip(), parts[i + 1]
        # strip subsequent comments and surrounding whitespace
        body = "\n".join(
            line for line in body.splitlines()
            if not line.lstrip().startswith("--")
        ).strip().rstrip(";")
        if body:
            queries[name] = body
    return queries


def execute_script(conn: sqlite3.Connection, sql_path: Path) -> None:
    """Execute a full SQL script (DDL etc.) without :name annotations."""
    conn.executescript(Path(sql_path).read_text())
    conn.commit()


def query_df(conn: sqlite3.Connection, sql: str,
             params: Optional[tuple] = None) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame."""
    return pd.read_sql_query(sql, conn, params=params)
