"""
data_loader.py
--------------
Loads all D2C churn-intelligence datasets from data/.
Handles filenames with spaces and suffixes like ' (1)'.
Returns a dict of DataFrames keyed by short dataset names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .utils import data_dir, get_logger

log = get_logger(__name__)

# ── Canonical short-name keyword map ─────────────────────────────────────────
# Order matters: more-specific patterns must come first.
_KEYWORD_MAP = [
    ("rfm_model",    "rfm_snapshot"),
    ("rfm",          "rfm_snapshot"),
    ("churn",        "churn_labels"),
    ("label",        "churn_labels"),
    ("customer",     "customers"),
    ("order",        "orders"),
    ("ticket",       "tickets"),
    ("support",      "tickets"),
    ("web",          "web_events"),
    ("event",        "web_events"),
    ("intervention", "interventions"),
    ("campaign",     "interventions"),
    ("snapshot",     "rfm_snapshot"),   # generic fallback after rfm/web
]

# Columns that are genuinely binary 0/1 and should stay as int (not bool)
# to avoid problems in downstream numeric operations.
_KEEP_AS_INT = {"returned", "reopened", "churn_next_60d", "marketing_consent"}


def _canonical_key(stem: str) -> str:
    """Map a file stem to a canonical dataset key."""
    clean = stem.lower().replace(" ", "_").replace("-", "_")
    for keyword, key in _KEYWORD_MAP:
        if keyword in clean:
            return key
    return clean   # fallback: use cleaned stem as-is


def _cast_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse columns whose names suggest a date."""
    date_hints = ("date", "signup", "created", "sent", "opened")
    for col in df.columns:
        if any(h in col.lower() for h in date_hints):
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
            except Exception:
                pass
    return df


def load_datasets(directory: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Discover and load every CSV file under `directory` (default: data/).

    Returns
    -------
    dict  mapping canonical key → DataFrame
          e.g. {'customers': df, 'orders': df, 'tickets': df, ...}
    """
    if directory is None:
        directory = data_dir()
    directory = Path(directory)

    csv_files = sorted(directory.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {directory}. "
            "Please place all dataset CSV files in the data/ folder."
        )

    datasets: Dict[str, pd.DataFrame] = {}

    for path in csv_files:
        key = _canonical_key(path.stem)
        log.info("Loading %-40s → key='%s'", path.name, key)
        try:
            df = pd.read_csv(path, low_memory=False)
            df = _cast_dates(df)
            datasets[key] = df
            log.info("  ✓  %d rows × %d cols", len(df), df.shape[1])
        except Exception as exc:
            log.warning("  ✗  Failed to load %s: %s", path.name, exc)

    if not datasets:
        raise RuntimeError("All CSV files failed to load.")

    _log_summary(datasets)
    return datasets


def _log_summary(datasets: Dict[str, pd.DataFrame]) -> None:
    log.info("=" * 56)
    log.info("DATASETS LOADED  (%d total)", len(datasets))
    log.info("%-20s  %8s  %8s", "Key", "Rows", "Cols")
    log.info("-" * 40)
    for key, df in datasets.items():
        log.info("%-20s  %8d  %8d", key, len(df), df.shape[1])
    log.info("=" * 56)


def get_df(datasets: Dict[str, pd.DataFrame], key: str) -> Optional[pd.DataFrame]:
    """Return dataset by canonical key, or None with a warning."""
    df = datasets.get(key)
    if df is None:
        log.warning("Dataset '%s' not found. Available keys: %s",
                    key, list(datasets.keys()))
    return df
