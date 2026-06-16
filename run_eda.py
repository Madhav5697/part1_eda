"""
run_eda.py
----------
Standalone runner — no Jupyter needed.
Loads data, runs all EDA charts (saved as HTML), and prints findings.
Run with:  py -3.14 run_eda.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── make sure src/ is importable ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_datasets, get_df
from src.data_quality import DataQualityAuditor
from src.eda_plotly import run_all_eda

print("=" * 60)
print("  D2C CHURN INTELLIGENCE — PART 1 EDA RUNNER")
print("=" * 60)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("\n[1/3] Loading datasets...")
datasets = load_datasets()

customers = get_df(datasets, "customers")
orders    = get_df(datasets, "orders")
tickets   = get_df(datasets, "tickets")
web       = get_df(datasets, "web_events")
churn     = get_df(datasets, "churn_labels")

# ── 2. Data quality audit ─────────────────────────────────────────────────────
print("\n[2/3] Running data quality audit...")
auditor  = DataQualityAuditor(datasets)
findings = auditor.run_all()
auditor.summary(findings)

# ── 3. EDA + hypotheses ───────────────────────────────────────────────────────
print("\n[3/3] Generating EDA charts (saved as HTML)...")
run_all_eda(customers, orders, tickets, web, churn)

# ── Summary ───────────────────────────────────────────────────────────────────
from src.utils import charts_dir, tables_dir
charts = sorted(charts_dir().glob("*.html"))
tables = sorted(tables_dir().glob("*.csv"))

print("\n" + "=" * 60)
print(f"  DONE — {len(charts)} charts, {len(tables)} tables generated")
print("=" * 60)
print(f"\nCharts  → {charts_dir()}")
print(f"Tables  → {tables_dir()}")
print("\nOpen any .html file in your browser to view interactive charts.")
