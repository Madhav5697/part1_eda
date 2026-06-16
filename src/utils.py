"""
utils.py
--------
Shared utility functions for the D2C Churn Intelligence project.
Provides logging, path management, styling helpers, and common formatters.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str = "churn_eda", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger that writes to stdout (idempotent)."""
    log = logging.getLogger(name)
    if log.handlers:
        return log          # already configured — don't add duplicate handlers
    log.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    log.addHandler(handler)
    return log


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (idempotent — safe to call multiple times)."""
    return setup_logger(name)


# Module-level convenience logger
logger = setup_logger()


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def project_root() -> Path:
    """Return the project root (parent of src/)."""
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Return the data directory path."""
    return project_root() / "data"


def outputs_dir() -> Path:
    """Return the outputs directory, creating sub-directories if needed."""
    out = project_root() / "outputs"
    (out / "charts").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    return out


def charts_dir() -> Path:
    return outputs_dir() / "charts"


def tables_dir() -> Path:
    return outputs_dir() / "tables"


# ---------------------------------------------------------------------------
# Matplotlib / Seaborn theme
# ---------------------------------------------------------------------------

PALETTE = {
    "primary":    "#2563EB",   # Royal Blue
    "secondary":  "#7C3AED",   # Violet
    "accent":     "#F59E0B",   # Amber
    "danger":     "#DC2626",   # Red
    "success":    "#16A34A",   # Green
    "warning":    "#EA580C",   # Orange
    "neutral":    "#6B7280",   # Grey
    "background": "#F8FAFC",   # Near-white
    "surface":    "#1E293B",   # Dark slate
}

CATEGORICAL_COLORS = [
    "#2563EB", "#7C3AED", "#F59E0B", "#DC2626",
    "#16A34A", "#0891B2", "#DB2777", "#9333EA",
]


def set_plot_style() -> None:
    """Apply a consistent, publication-ready matplotlib style."""
    sns.set_theme(style="whitegrid", palette=CATEGORICAL_COLORS)
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "axes.edgecolor":    "#CBD5E1",
        "axes.linewidth":    0.8,
        "axes.titlesize":    14,
        "axes.titleweight":  "bold",
        "axes.labelsize":    11,
        "axes.labelcolor":   "#1E293B",
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "xtick.color":       "#64748B",
        "ytick.color":       "#64748B",
        "legend.fontsize":   9,
        "legend.framealpha": 0.9,
        "grid.color":        "#E2E8F0",
        "grid.linewidth":    0.6,
        "font.family":       "DejaVu Sans",
        "figure.dpi":        120,
        "savefig.dpi":       150,
        "savefig.bbox":      "tight",
        "savefig.facecolor": "white",
    })


# Alias so eda.py can call `apply_style()`
apply_style = set_plot_style


# ---------------------------------------------------------------------------
# Figure / table I/O
# ---------------------------------------------------------------------------

def save_figure(fig: plt.Figure, filename: str, subdir: str = "charts") -> Path:
    """Save a matplotlib figure to outputs/charts or outputs/tables."""
    dest = outputs_dir() / subdir / filename
    fig.savefig(dest, dpi=150, bbox_inches="tight", facecolor="white")
    logger.info("Chart saved → %s", dest)
    return dest


def save_table(df: pd.DataFrame, filename: str) -> Path:
    """Save a DataFrame as CSV to outputs/tables/."""
    dest = tables_dir() / filename
    df.to_csv(dest, index=False)
    logger.info("Table saved → %s", dest)
    return dest


# ---------------------------------------------------------------------------
# DataFrame display helpers
# ---------------------------------------------------------------------------

def df_info_summary(df: pd.DataFrame, name: str = "") -> pd.DataFrame:
    """
    Return a tidy DataFrame summarising column dtypes, null counts,
    null percentage, and sample values.
    """
    rows = []
    for col in df.columns:
        series = df[col]
        rows.append({
            "dataset":      name,
            "column":       col,
            "dtype":        str(series.dtype),
            "non_null":     series.notna().sum(),
            "null_count":   series.isna().sum(),
            "null_pct":     round(series.isna().mean() * 100, 2),
            "unique":       series.nunique(),
            "sample_values": str(series.dropna().iloc[:3].tolist()),
        })
    return pd.DataFrame(rows)


def highlight_nulls(df: pd.DataFrame) -> Any:
    """Styler that highlights cells with high null percentages."""
    def _color(val: Any) -> str:
        if isinstance(val, float) and val >= 30:
            return "background-color: #FEE2E2; color: #991B1B; font-weight: bold"
        if isinstance(val, float) and val >= 10:
            return "background-color: #FEF3C7; color: #92400E"
        return ""
    # pandas >=2.1 renamed applymap → map; support both
    styler = df.style
    try:
        return styler.map(_color, subset=["null_pct"])
    except AttributeError:
        return styler.applymap(_color, subset=["null_pct"])


def section_header(title: str, width: int = 70) -> str:
    """Return a formatted section header string for notebook markdown."""
    bar = "─" * width
    return f"\n{bar}\n  {title}\n{bar}\n"


def pretty_print_df(df: pd.DataFrame, max_rows: int = 20) -> None:
    """Print a DataFrame with pandas display options for notebooks."""
    with pd.option_context(
        "display.max_columns", None,
        "display.max_rows", max_rows,
        "display.float_format", "{:.4f}".format,
        "display.width", 120,
    ):
        print(df.to_string(index=False))


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Return (lower, upper) IQR-fence bounds."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def flag_outliers(df: pd.DataFrame, col: str, k: float = 1.5) -> pd.Series:
    """Return a boolean mask True where values are IQR outliers."""
    lo, hi = iqr_bounds(df[col].dropna(), k)
    return (df[col] < lo) | (df[col] > hi)


def cohen_h(p1: float, p2: float) -> float:
    """Effect size (Cohen's h) for two proportions."""
    return 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def humanise_bytes(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n //= 1024
    return f"{n:.1f} TB"


def color_gradient(n: int, cmap_name: str = "Blues") -> list[str]:
    """Return n hex colour strings from a matplotlib colormap."""
    cmap = plt.get_cmap(cmap_name)
    return [
        "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, _ in [cmap(i / max(n - 1, 1)) for i in range(n)]
    ]
