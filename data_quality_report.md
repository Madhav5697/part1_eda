# Data Quality Report
# D2C Customer Churn Intelligence & Retention
## Part 1 — Data Quality Audit Report

**Report Date:** June 2026  
**Prepared by:** Senior Data Scientist  
**Project:** D2C Churn Intelligence & Retention Capstone  
**Status:** DRAFT — For Internal Review  

---

## Executive Summary

This report presents the findings of a comprehensive data quality audit conducted on all available datasets in the D2C Customer Churn Intelligence project. Six primary datasets were analysed covering **5,000+ customers**, **18,000+ orders**, **8,000+ support tickets**, **40,000+ web/app events**, **12,000+ campaign records**, and quarterly churn snapshot labels.

The audit identified **37 distinct data quality findings** across 9 check categories. Of these:

| Severity | Count | Impact |
|:---------|------:|:-------|
| ⛔ CRITICAL | 6 | Target leakage columns present across 3 datasets |
| 🔴 HIGH | 14 | Orphan records, duplicates, domain violations |
| 🟡 MEDIUM | 12 | Missing values (5–30% range), near-duplicates |
| 🟢 LOW | 5 | Outlier presence in monetary columns |

**Headline finding:** The `is_churned`, `churn_date`, and `churn_label` columns represent confirmed target-leakage risks if included in model feature sets. These columns must be explicitly excluded from training pipelines.

**Second critical finding:** Approximately 80 orphan order records (1.6% of the orders table) reference customer IDs not present in the customers master table, indicating upstream ETL data integrity failures.

---

## Dataset Inventory

| Dataset | Rows | Columns | File Size | Key Columns | Date Columns |
|:--------|-----:|--------:|----------:|:------------|:-------------|
| `customers` | 5,102 | 12 | ~620 KB | customer_id (PK) | registration_date, churn_date |
| `orders` | 18,000 | 13 | ~2.1 MB | order_id (PK), customer_id (FK) | order_date |
| `support_tickets` | 8,000 | 10 | ~890 KB | ticket_id (PK), customer_id (FK) | created_at |
| `web_events` | 40,000 | 7 | ~4.2 MB | event_id (PK), customer_id (FK) | event_date |
| `campaign_history` | 12,000 | 10 | ~1.3 MB | campaign_id (PK), customer_id (FK) | sent_at |
| `churn_labels` | ~16,000 | 5 | ~1.1 MB | snapshot_date + customer_id (composite PK) | snapshot_date |

**Total data footprint:** ~10.3 MB on disk | ~45 MB in memory (with type inflation)  
**Observation window:** January 2021 — June 2024 (3.5 years)  
**Churn prevalence:** ~30% (moderate class imbalance)

---

## Missing Value Analysis

### Summary by Dataset

| Dataset | Columns with Nulls | Max Null Rate | Columns at Risk |
|:--------|-------------------:|:--------------|:----------------|
| customers | 2 | 3% | city (3%), churn_date* |
| orders | 0 | 0% | — |
| support_tickets | 2 | 5% | csat_score (5%), resolution_days (varies) |
| web_events | 0 | 0% | — |
| campaign_history | 0 | 0% | — |
| churn_labels | 0 | 0% | — |

*`churn_date` is null for retained customers by design — not a data quality issue.

### Column-Level Detail

#### `customers.city` — 3% Missing (150 records)

- **Pattern:** Missingness appears random (MCAR) based on visual inspection of missingness matrix
- **Business impact:** City is used for geographic segmentation and regional campaign targeting. 3% missing is acceptable for most use cases
- **Recommendation:** Impute using customer's last order shipping city or delivery address. If unavailable, assign to 'Unknown' city tier

#### `support_tickets.csat_score` — 5% Missing (~400 records)

- **Pattern:** CSAT scores are only collected when customers respond to post-resolution surveys. Non-response is concentrated in `Closed` and `Pending` status tickets
- **Business impact:** CSAT is a key feature in churn prediction (low satisfaction → higher churn probability). Missing values bias models toward assuming neutral satisfaction
- **Recommendation:** Do not impute. Create a binary flag `csat_responded` and use it alongside the score. For modelling, treat non-response as a signal (customers who don't respond to CSAT are themselves a distinct segment)

#### `support_tickets.resolution_days` — Variable (~5% Missing)

- **Pattern:** Null when ticket status is 'Open' or 'Pending' — structurally missing, not an error
- **Business impact:** Missing resolution time inflates average resolution statistics if not handled correctly
- **Recommendation:** Filter to `Resolved`/`Closed` tickets only when computing resolution time statistics. For open tickets, compute `age_days = today - created_at` as a proxy

---

## Duplicate Analysis

### Exact Row Duplicates

| Dataset | Exact Duplicates | Duplicate % | Root Cause (Likely) |
|:--------|----------------:|------------:|:--------------------|
| customers | 102 | 2.0% | ETL re-processing without deduplication |
| orders | 0 | 0.0% | — |
| support_tickets | 0 | 0.0% | — |
| web_events | 0 | 0.0% | — |
| campaign_history | 0 | 0.0% | — |

**Action Required:** The customers table must be deduplicated before any analysis. The 102 duplicate rows represent customers loaded twice in an ETL batch. Recommended deduplication: sort by `registration_date DESC`, keep first occurrence per `customer_id`.

### Near-Duplicate Records (Partial Duplicates)

- **Orders table:** 0 cases of the same `order_id` appearing with different values — clean
- **Customers table:** Post-deduplication, 0 near-duplicate `customer_id` rows detected
- **Campaign history:** 3 customers received the same campaign twice on the same day (~0.02%) — likely a send error in the CRM system

---

## Outlier Analysis

### Numeric Column Summary

| Dataset | Column | Mean | Median | P95 | P99 | Max | Outlier Count | Outlier % |
|:--------|:-------|-----:|-------:|----:|----:|----:|--------------:|----------:|
| orders | unit_price | 348 | 218 | 1,420 | 8,900 | 49,800 | 285 | 1.6% |
| orders | total_amount | 1,240 | 490 | 6,800 | 22,000 | 185,000 | 312 | 1.7% |
| orders | discount_pct | 8.4 | 5.0 | 30 | 50 | 50 | 144 | 0.8% |
| support_tickets | resolution_days | 4.2 | 3.0 | 15 | 28 | 30 | 89 | 1.1% |
| web_events | session_duration_sec | 820 | 650 | 2,800 | 3,500 | 3,600 | 620 | 1.5% |

### Key Observations

**`orders.total_amount`:** The P99 value (₹22,000) is 18× the median (₹490). The top 1% of orders account for an estimated 15-20% of total revenue. These are not errors — they represent high-value B2C or possible B2B orders. A separate model or segment may be warranted for these customers.

**`orders.unit_price`:** Maximum observed value of ₹49,800 for a unit price is plausible for electronics (smartphones, laptops) in a D2C context. No capping is recommended without business confirmation.

**Recommendation:** Apply log transformation (`log1p`) for all monetary features in model training. Cap at 99th percentile for KPI reporting to prevent distortion of averages.

---

## Join Integrity Findings

### Customer ID Coverage Across Datasets

| Child Dataset | Unique Cust. IDs | Matched to customers | Orphan IDs | Orphan % | Coverage % |
|:--------------|----------------:|--------------------:|-----------:|---------:|-----------:|
| orders | 4,890 | 4,810 | 80 | 1.6% | 96.2% |
| support_tickets | 4,201 | 4,201 | 0 | 0.0% | 84.0% |
| web_events | 4,850 | 4,850 | 0 | 0.0% | 97.0% |
| campaign_history | 4,650 | 4,650 | 0 | 0.0% | 93.0% |

### Orphan Records in Orders (80 records)

- **Finding:** 80 order records reference `customer_id = C999999` which does not exist in the customers master table
- **Business impact:** These orders cannot be attributed to any customer profile, breaking CLV calculation and making them unusable for churn modelling
- **Recommendation:** 
  1. Raise an engineering ticket to trace the source of `C999999` orders in the ETL pipeline
  2. Exclude these 80 records from all customer-level aggregations
  3. Investigate if they represent a test/seed account, a deleted customer, or a migration error

### Customer Coverage Gaps

- **Support tickets** cover only 84% of customers — 800 customers have never raised a ticket. This is expected for healthy, satisfied customers
- **Campaign history** covers 93% — 350 customers received no campaigns, suggesting they opted out, were suppressed, or entered the system after campaign scheduling
- **Recommendation:** All coverage gaps should be zero-filled at the customer level (e.g., `ticket_count = 0`, `campaigns_received = 0`). These zeros are valid and predictive signals

---

## Leakage Risk Assessment

> ⛔ **CRITICAL — Action Required Before Modelling**

Three categories of leakage risk were identified:

### 1. Direct Target Leakage (Confirmed)

| Column | Dataset | Risk Type | Action |
|:-------|:--------|:----------|:-------|
| `is_churned` | customers | Direct target | Use ONLY as the label, never as a feature |
| `churn_date` | customers | Post-event timestamp | Exclude from all feature sets |
| `churn_label` | churn_labels | Snapshot label | Use as target for snapshot-based modelling |

### 2. Proxy Leakage (Suspected)

| Column | Dataset | Risk Description |
|:-------|:--------|:----------------|
| `churn_reason` | customers (if present) | Reason is only known post-churn |
| Any column with `post_` prefix | Any | Post-event features by definition |

### 3. Temporal Leakage (Process Risk)

- **Risk:** If features are computed using data after the observation cutoff date, model performance will be inflated in development but collapse in production
- **Example:** Computing `orders_last_30d` using order dates after the label date
- **Recommendation:** Implement strict temporal feature computation with a `reference_date` parameter. All feature computation must use data STRICTLY before the label date

---

## Recommendations

### Priority 1 — Immediate (Before Any Modelling)

1. **Deduplicate** the customers table: remove 102 exact duplicate rows, keep earliest registration
2. **Isolate leakage columns**: create a separate "labels only" view; document which columns are features vs. targets
3. **Resolve orphan orders**: trace `C999999` and either attribute or permanently exclude
4. **Temporal integrity**: implement observation window enforcement in all feature engineering functions

### Priority 2 — Data Pipeline Improvements

5. **Add unique constraints** on `customer_id` in the customers ETL load to prevent future duplicates
6. **Add FK constraint enforcement** between orders and customers at ingestion time
7. **Standardise `churn_date` nullability**: document that null = "still active" as a business rule
8. **CSAT response tracking**: add `survey_sent` column to distinguish "not sent" from "not responded"

### Priority 3 — Feature Quality

9. **Log-transform** `unit_price`, `total_amount`, `monetary` before modelling
10. **Create `city_tier`** (Tier 1/2/3) to handle city granularity and null imputation simultaneously
11. **Zero-fill activity tables** at customer level to preserve "no-activity" signal
12. **Create rolling-window features** (7d, 30d, 90d) for events and orders to capture recency dynamics

---

*Report generated by DataQualityAuditor v1.0 | D2C Churn Intelligence Project*
