# 🛍️ D2C Customer Churn Intelligence & Retention
## Part 1 — Data Audit, EDA & Business Understanding

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Status](https://img.shields.io/badge/Status-Complete-green)

---

## 📋 Project Overview

A D2C personal-care brand wants to reduce customer churn without blindly giving discounts. This repository contains **Part 1** of the capstone: a comprehensive data audit, exploratory data analysis, and business understanding layer that forms the foundation for all downstream modelling and retention strategies.

**Business objective:** Understand *who* is churning, *when* they churn, and *what behavioural patterns* precede churn — before building any predictive model.

---

## 📁 Repository Structure

```
part1-eda/
│
├── README.md                   ← This file
├── requirements.txt            ← All Python dependencies
├── eda_audit.ipynb             ← Main analysis notebook (run this)
├── data_quality_report.md      ← Full DQ audit findings
├── business_memo.md            ← Business-facing memo (CRM/Marketing/Product)
│
├── data/                       ← ⚠️ Place your CSV datasets here
│   ├── customers.csv
│   ├── orders.csv
│   ├── support_tickets.csv
│   ├── web_events.csv          (or similar name)
│   ├── campaign_history.csv    (or similar name)
│   └── churn_labels.csv
│
├── src/
│   ├── __init__.py
│   ├── utils.py                ← Logging, paths, plot theme, stat helpers
│   ├── data_loader.py          ← Auto-discovers all CSVs, smart type inference
│   ├── data_quality.py         ← 9-check DQ audit engine
│   └── eda.py                  ← 10 charts, 5 hypotheses, RFM, business findings
│
└── outputs/
    ├── charts/                 ← All saved PNG charts (auto-generated)
    └── tables/                 ← All saved CSV summary tables (auto-generated)
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd part1-eda
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your datasets

Download the dataset package from the project Google Drive and place **all CSV files** into the `data/` folder:

```
data/
├── customers.csv
├── orders.csv
├── support_tickets.csv
├── (web events file)
├── (campaign/intervention file)
└── (churn labels file)
```

> **Important:** The data loader auto-discovers all CSVs by filename. You do **not** need to rename files. The loader uses fuzzy name matching (`customer`, `order`, `ticket`, `event`, `campaign`, `churn`).

---

## ▶️ Execution Steps

### Option A — Jupyter Notebook (Recommended)

```bash
jupyter notebook eda_audit.ipynb
```

Then run all cells top-to-bottom (`Kernel → Restart & Run All`).

### Option B — JupyterLab

```bash
jupyter lab eda_audit.ipynb
```

### Option C — VS Code

Open `eda_audit.ipynb` in VS Code with the Jupyter extension and click **Run All**.

---

## 📊 Outputs Generated

Running the notebook produces the following files automatically:

### `outputs/charts/`
| File | Description |
|------|-------------|
| `01_churn_distribution.png` | Overall churn rate + churn by loyalty tier |
| `02_customer_demographics.png` | Age, gender, city, acquisition channel |
| `03_order_behavior.png` | Order value distribution, frequency, category, status |
| `04_rfm_segmentation.png` | RFM segment scatter + distribution |
| `05_support_analysis.png` | Ticket category, CSAT, resolution time, escalation |
| `06_web_activity.png` | Event types, platform split, session duration, funnel |
| `07_campaign_engagement.png` | Open/click/conversion rates, revenue attribution |
| `08_churn_cohort.png` | Monthly cohort churn rate heatmap |
| `09_refund_analysis.png` | Return rate by category, returner vs. non-returner churn |
| `10_inactivity_heatmap.png` | Days since last order by tier × city |
| `h1_ticket_churn.png` | Hypothesis 1: ticket count vs. churn rate |
| `h2_frequency_churn.png` | Hypothesis 2: purchase frequency vs. churn rate |
| `h3_campaign_churn.png` | Hypothesis 3: campaign open rate vs. churn rate |
| `h4_tier_churn.png` | Hypothesis 4: loyalty tier vs. churn rate |
| `h5_inactivity_churn.png` | Hypothesis 5: digital inactivity vs. churn rate |
| `dq_missing_*.png` | Missing value matrix per dataset |
| `dq_outliers_*.png` | Outlier box plots per dataset |

### `outputs/tables/`
| File | Description |
|------|-------------|
| `dataset_inventory.csv` | Shape, size, memory, date/ID/bool columns per dataset |
| `schema_summary.csv` | Per-column: dtype, null count, null %, unique values |
| `key_analysis.csv` | PK/FK identification and cardinality |
| `join_coverage.csv` | Customer ID coverage across all child tables |
| `dq_findings.csv` | All 37 DQ findings with severity, evidence, recommendations |
| `duplicate_analysis.csv` | Duplicate counts per dataset |
| `date_audit.csv` | Date column range, future date counts per dataset |
| `rfm_scores.csv` | Customer-level R, F, M scores and segments |
| `cohort_churn_rates.csv` | Monthly cohort sizes and churn rates |
| `inactivity_heatmap.csv` | Median days since last order by tier × city |
| `h1_ticket_churn.csv` | Hypothesis 1 supporting table |
| `h2_frequency_churn.csv` | Hypothesis 2 supporting table |
| `h3_campaign_churn.csv` | Hypothesis 3 supporting table |
| `h4_tier_churn.csv` | Hypothesis 4 supporting table |
| `h5_inactivity_churn.csv` | Hypothesis 5 supporting table |
| `business_findings.csv` | Prioritised business findings |

---

## 🎯 Business Objective

This analysis answers the following questions **before** any model is built:

1. What is the current churn rate and how is it distributed?
2. Which customer segments are at the highest risk?
3. What behavioural signals precede churn?
4. Which data quality issues could corrupt downstream modelling?
5. What should the retention team focus on first?

---

## 📄 Deliverable Summary

| Deliverable | Location | Audience |
|-------------|----------|----------|
| Full EDA notebook | `eda_audit.ipynb` | Data Science / Technical |
| Data quality report | `data_quality_report.md` | Data Engineering / Analytics |
| Business memo | `business_memo.md` | CRM / Marketing / Product |
| Charts (15+) | `outputs/charts/` | All teams |
| Summary tables (15+) | `outputs/tables/` | Analytics / DS |

---

## 🔗 Part Navigation

| Part | Focus | Repository |
|------|-------|------------|
| **Part 1** ← You are here | Data Audit & EDA | This repo |
| Part 2 | RFM Segmentation & Retention Strategy | Separate repo |
| Part 3 | Churn Prediction Model & Model Card | Separate repo |
| Part 4 | FastAPI Churn Scoring Service | Separate repo |

---

## ⚠️ Important Notes

- **No credentials or API keys** are present in this repository
- **Relative paths only** — all file references use `Path(__file__).parent` style
- **Data files are NOT committed** — add `data/*.csv` to `.gitignore`
- All outputs are reproducible — delete `outputs/` and re-run the notebook to regenerate

---

*D2C Churn Intelligence Capstone | Part 1 | June 2026*
