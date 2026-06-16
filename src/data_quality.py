"""
data_quality.py
---------------
Data quality audit engine for the D2C Churn dataset.
Covers: missing values, duplicates, outliers, FK integrity,
date consistency, domain violations, and leakage risk.
Uses ACTUAL column names from the provided datasets.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import missingno as msno
    _MISSINGNO = True
except Exception:
    # missingno not installed, or a DLL / system-level import failure.
    # Run `pip install missingno` to enable missing-value matrix plots.
    msno = None          # type: ignore[assignment]
    _MISSINGNO = False

from .utils import charts_dir, tables_dir, get_logger

log = get_logger(__name__)


# ── Finding dataclass ─────────────────────────────────────────────────────────

@dataclass
class DQFinding:
    dataset:        str
    check:          str
    column:         str
    severity:       str      # CRITICAL / HIGH / MEDIUM / LOW
    count:          int
    pct:            float
    description:    str
    recommendation: str
    sample_values:  List = field(default_factory=list)


# ── Auditor ───────────────────────────────────────────────────────────────────

class DataQualityAuditor:
    """Run all DQ checks and collect structured findings."""

    def __init__(self, datasets: Dict[str, pd.DataFrame]):
        self.datasets = datasets
        self.findings: List[DQFinding] = []

    # ── helpers ───────────────────────────────────────────────────────────────

    def _df(self, key: str) -> Optional[pd.DataFrame]:
        return self.datasets.get(key)

    def _add(self, **kwargs) -> None:
        self.findings.append(DQFinding(**kwargs))

    # ── 1. Missing values ─────────────────────────────────────────────────────

    def check_missing(self) -> None:
        for key, df in self.datasets.items():
            null_counts = df.isnull().sum()
            for col, cnt in null_counts.items():
                if cnt == 0:
                    continue
                pct = cnt / len(df) * 100
                sev = ("CRITICAL" if pct > 30
                       else "HIGH"   if pct > 10
                       else "MEDIUM" if pct > 3
                       else "LOW")
                self._add(
                    dataset=key, check="missing_values", column=col,
                    severity=sev, count=int(cnt), pct=round(pct, 2),
                    description=f"{cnt} nulls ({pct:.1f}%) in '{col}'",
                    recommendation=(
                        f"Investigate nullability of '{col}'; "
                        "consider imputation or a missing-indicator flag"
                    ),
                )
        log.info("✓ Missing value check complete")

    # ── 2. Duplicates ─────────────────────────────────────────────────────────

    def check_duplicates(self) -> None:
        pk_map = {
            "customers":    "customer_id",
            "orders":       "order_id",
            "tickets":      "ticket_id",
            "churn_labels": "customer_id",
            "web_events":   "customer_id",
            "rfm_snapshot": "customer_id",
        }
        for key, df in self.datasets.items():
            # Full-row duplicates
            exact = int(df.duplicated().sum())
            if exact > 0:
                pct = exact / len(df) * 100
                self._add(
                    dataset=key, check="exact_row_duplicates", column="ALL",
                    severity="HIGH", count=exact, pct=round(pct, 2),
                    description=f"{exact} exact duplicate rows ({pct:.1f}%)",
                    recommendation="Deduplicate before analysis; trace ETL pipeline",
                )
            # Primary-key duplicates
            pk = pk_map.get(key)
            if pk and pk in df.columns:
                dup_pk = int(df[pk].duplicated().sum())
                if dup_pk > 0:
                    pct = dup_pk / len(df) * 100
                    sev = "CRITICAL" if pct > 5 else "HIGH"
                    sample = df.loc[df[pk].duplicated(keep=False), pk].head(5).tolist()
                    self._add(
                        dataset=key, check="pk_duplicates", column=pk,
                        severity=sev, count=dup_pk, pct=round(pct, 2),
                        description=f"{dup_pk} duplicate values in PK '{pk}'",
                        recommendation=f"Resolve duplicate PKs; keep latest record per {pk}",
                        sample_values=sample,
                    )
        log.info("✓ Duplicate check complete")

    # ── 3. Outliers (IQR) ─────────────────────────────────────────────────────

    def check_outliers(self) -> None:
        numeric_targets: Dict[str, List[str]] = {
            "orders":     ["gross_amount", "discount_pct", "delivery_days", "quantity"],
            "tickets":    ["resolution_hours", "sentiment_score"],
            "web_events": ["sessions_30d", "product_views_30d", "last_visit_days_ago"],
        }
        for key, cols in numeric_targets.items():
            df = self._df(key)
            if df is None:
                continue
            for col in cols:
                if col not in df.columns:
                    continue
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if s.empty:
                    continue
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                n_out = int(((s < lo) | (s > hi)).sum())
                if n_out > 0:
                    pct = n_out / len(s) * 100
                    sev = "HIGH" if pct >= 5 else "MEDIUM"
                    self._add(
                        dataset=key, check="outliers", column=col,
                        severity=sev, count=n_out, pct=round(pct, 2),
                        description=(
                            f"{n_out} outliers ({pct:.1f}%) in '{col}' "
                            f"[IQR fence: {lo:.1f} – {hi:.1f}]"
                        ),
                        recommendation="Apply log1p transform or P99 cap before modelling",
                        sample_values=[round(lo, 2), round(hi, 2), round(float(s.max()), 2)],
                    )
        log.info("✓ Outlier check complete")

    # ── 4. FK / join integrity ────────────────────────────────────────────────

    def check_fk_integrity(self) -> None:
        customers = self._df("customers")
        if customers is None or "customer_id" not in customers.columns:
            return
        valid_ids = set(customers["customer_id"].dropna().astype(str))

        child_tables = {
            "orders":        "customer_id",
            "tickets":       "customer_id",
            "web_events":    "customer_id",
            "interventions": "customer_id",
            "churn_labels":  "customer_id",
            "rfm_snapshot":  "customer_id",
        }
        for key, fk_col in child_tables.items():
            df = self._df(key)
            if df is None or fk_col not in df.columns:
                continue
            orphan_mask = ~df[fk_col].astype(str).isin(valid_ids)
            n_orphan = int(orphan_mask.sum())
            if n_orphan > 0:
                pct = n_orphan / len(df) * 100
                sample = df.loc[orphan_mask, fk_col].head(5).tolist()
                self._add(
                    dataset=key, check="fk_integrity", column=fk_col,
                    severity="HIGH", count=n_orphan, pct=round(pct, 2),
                    description=(
                        f"{n_orphan} records in '{key}' have a "
                        "customer_id not found in the customers table"
                    ),
                    recommendation="Exclude orphan records; trace ETL source for missing IDs",
                    sample_values=sample,
                )
        log.info("✓ FK integrity check complete")

    # ── 5. Domain violations ──────────────────────────────────────────────────

    def check_domain(self) -> None:
        """
        Check domain constraints on numeric columns.
        Columns are cast to numeric before checking so bool/object dtypes
        do not cause false negatives.
        """
        rules: Dict[str, Dict[str, Any]] = {
            "orders": {
                "gross_amount":  lambda s: s < 0,
                "discount_pct":  lambda s: (s < 0) | (s > 1),
                "delivery_days": lambda s: s < 0,
                "returned":      lambda s: ~s.isin([0, 1]),
            },
            "tickets": {
                "resolution_hours": lambda s: s < 0,
                "sentiment_score":  lambda s: (s < -1) | (s > 1),
                "reopened":         lambda s: ~s.isin([0, 1]),
            },
            "churn_labels": {
                "churn_next_60d": lambda s: ~s.isin([0, 1]),
            },
        }
        for key, col_rules in rules.items():
            df = self._df(key)
            if df is None:
                continue
            for col, rule in col_rules.items():
                if col not in df.columns:
                    continue
                # Always work on a numeric series (handles bool, int, float)
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                violations = int(rule(s).sum())
                if violations > 0:
                    pct = violations / len(s) * 100
                    self._add(
                        dataset=key, check="domain_violation", column=col,
                        severity="HIGH", count=violations, pct=round(pct, 2),
                        description=f"{violations} domain violations in '{col}'",
                        recommendation=f"Investigate and correct invalid values in '{col}'",
                    )
        log.info("✓ Domain check complete")

    # ── 6. Date consistency ───────────────────────────────────────────────────

    def check_dates(self) -> None:
        future_cutoff = pd.Timestamp.now() + pd.Timedelta(days=30)
        date_targets: Dict[str, List[str]] = {
            "customers": ["signup_date"],
            "orders":    ["order_date"],
            "tickets":   ["ticket_date"],
        }
        for key, cols in date_targets.items():
            df = self._df(key)
            if df is None:
                continue
            for col in cols:
                if col not in df.columns:
                    continue
                parsed = pd.to_datetime(df[col], errors="coerce")
                n_null   = int(parsed.isnull().sum())
                n_future = int((parsed > future_cutoff).sum())
                if n_null > 0:
                    self._add(
                        dataset=key, check="date_parse_errors", column=col,
                        severity="MEDIUM", count=n_null,
                        pct=round(n_null / len(df) * 100, 2),
                        description=f"{n_null} unparseable dates in '{col}'",
                        recommendation="Standardise date format to ISO 8601 (YYYY-MM-DD)",
                    )
                if n_future > 0:
                    self._add(
                        dataset=key, check="future_dates", column=col,
                        severity="LOW", count=n_future,
                        pct=round(n_future / len(df) * 100, 2),
                        description=f"{n_future} dates after today in '{col}'",
                        recommendation="Verify if future dates are valid or data entry errors",
                    )
        log.info("✓ Date consistency check complete")

    # ── 7. Leakage risk ───────────────────────────────────────────────────────

    def check_leakage(self) -> None:
        leakage_targets: Dict[str, List[str]] = {
            "churn_labels": ["churn_next_60d", "snapshot_date", "split"],
            "rfm_snapshot": ["churn_next_60d"],
        }
        for key, cols in leakage_targets.items():
            df = self._df(key)
            if df is None:
                continue
            for col in cols:
                if col in df.columns:
                    self._add(
                        dataset=key, check="leakage_risk", column=col,
                        severity="CRITICAL",
                        count=int(df[col].notna().sum()), pct=100.0,
                        description=(
                            f"'{col}' in '{key}' is the target label "
                            "or is derived from the target window"
                        ),
                        recommendation=(
                            f"NEVER use '{col}' as a model input feature — "
                            "this is target leakage"
                        ),
                    )
        log.info("✓ Leakage risk check complete")

    # ── Run all ───────────────────────────────────────────────────────────────

    def run_all(self) -> pd.DataFrame:
        """Run every check; return a sorted findings DataFrame."""
        self.findings = []
        self.check_missing()
        self.check_duplicates()
        self.check_outliers()
        self.check_fk_integrity()
        self.check_domain()
        self.check_dates()
        self.check_leakage()

        if not self.findings:
            return pd.DataFrame()

        rows = [
            {
                "Dataset":        f.dataset,
                "Check":          f.check,
                "Column":         f.column,
                "Severity":       f.severity,
                "Count":          f.count,
                "Pct":            f.pct,
                "Description":    f.description,
                "Recommendation": f.recommendation,
            }
            for f in self.findings
        ]
        df = pd.DataFrame(rows)
        sev_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        df["Severity"] = pd.Categorical(df["Severity"], categories=sev_order, ordered=True)
        df = df.sort_values(["Severity", "Dataset", "Check"]).reset_index(drop=True)

        out = tables_dir() / "dq_findings.csv"
        df.to_csv(out, index=False)
        log.info("DQ findings saved → %s", out)
        return df

    # ── Missing matrix plots ──────────────────────────────────────────────────

    def plot_missing_matrices(self) -> None:
        if not _MISSINGNO:
            log.warning("missingno not installed — skipping missing matrix plots")
            return
        for key, df in self.datasets.items():
            if df.isnull().sum().sum() == 0:
                continue
            fig, ax = plt.subplots(figsize=(10, 4))
            msno.matrix(df.sample(min(len(df), 300)), ax=ax, sparkline=False)
            ax.set_title(f"Missing Value Matrix — {key}")
            plt.tight_layout()
            out = charts_dir() / f"dq_missing_{key}.png"
            plt.savefig(out, dpi=130, bbox_inches="tight")
            plt.show()
            plt.close(fig)

    # ── Console summary ───────────────────────────────────────────────────────

    def summary(self, findings: pd.DataFrame) -> None:
        if findings is None or findings.empty:
            print("✅ No DQ issues found!")
            return
        sev_counts = findings["Severity"].value_counts()
        print("\n" + "=" * 60)
        print("  DATA QUALITY AUDIT SUMMARY")
        print("=" * 60)
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            n = sev_counts.get(sev, 0)
            icon = {"CRITICAL": "⛔", "HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}[sev]
            print(f"  {icon} {sev:8s}: {n:3d} finding(s)")
        print(f"\n  Total: {len(findings)} findings")
        print("=" * 60)
        critical_high = findings[findings["Severity"].isin(["CRITICAL", "HIGH"])].head(10)
        if not critical_high.empty:
            print("\nTop CRITICAL / HIGH findings:")
            for _, row in critical_high.iterrows():
                print(f"  [{row['Severity']:8}] {row['Dataset']:15} | "
                      f"{row['Column']:25} → {row['Description'][:65]}")
