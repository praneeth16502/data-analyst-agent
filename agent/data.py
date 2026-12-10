"""Load any tabular file into one DataFrame, cached as Parquet. No dataset-specific logic."""
import os
from pathlib import Path

import pandas as pd

SOURCE_COL = "_source_sheet"  # provenance column added when a workbook has several sheets


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    # Object columns can mix ints and strings (e.g. IDs like 489434 and 'C489449').
    # Store them as text so Parquet accepts them and comparisons behave consistently.
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype("string")
    return df


def _read_source(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)
        if len(sheets) == 1:
            return next(iter(sheets.values()))
        columns = {tuple(d.columns) for d in sheets.values()}
        if len(columns) != 1:
            raise ValueError(f"{path.name}: sheets have different columns; multi-table input is not supported")
        # Keep the sheet name so the agent can see (and check) any overlap between sheets.
        return pd.concat([d.assign(**{SOURCE_COL: name}) for name, d in sheets.items()], ignore_index=True)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def prepare(path: str | Path) -> Path:
    """Return the path of a Parquet copy of `path`, building it if missing or stale."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return path
    cache = path.with_suffix(".parquet")
    if not cache.exists() or cache.stat().st_mtime < path.stat().st_mtime:
        cache.unlink(missing_ok=True)
        _normalise(_read_source(path)).to_parquet(cache, index=False)
        # Read-only: the agent's code reads this file, and an analyst agent must never change the data.
        # A guard against accidents, not a security boundary (code running as the same user can undo it).
        os.chmod(cache, 0o444)
    return cache


def load(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(prepare(path))
