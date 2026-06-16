"""
eda.py
------
All EDA charts and churn-risk hypotheses for Part 1.
Uses the ACTUAL column names from the provided datasets.

Dataset columns (canonical loader keys):
  customers  : customer_id, signup_date, city_tier, age_group,
               acquisition_channel, loyalty_tier, preferred_category,
               skin_type, marketing_consent
  orders     : order_id, customer_id, order_date, category, quantity,
               gross_amount, discount_pct, delivery_days, returned, rating
  tickets    : ticket_id, customer_id, ticket_date, issue_type,
               support_channel, resolution_hours, sentiment_score, reopened
  web_events : customer_id, snapshot_date, sessions_30d, product_views_30d,
               cart_adds_30d, wishlist_adds_30d, abandoned_carts_30d,
               email_opens_30d, campaign_clicks_30d, last_visit_days_ago
  churn_labels: customer_id, snapshot_date, churn_next_60d, split
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

from .utils import apply_style, charts_dir, tables_dir, PALETTE

apply_style()

# Reference snapshot date used throughout
_SNAPSHOT = pd.Timestamp("2025-09-30")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _savefig(name: str) -> Path:
    """Save current figure, display, close, and return path."""
    p = charts_dir() / name
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")
    return p


def _save_table(df: pd.DataFrame, name: str) -> Path:
    p = tables_dir() / name
    df.to_csv(p, index=False)
    return p


def _merge_churn(df: pd.DataFrame,
                 churn: Optional[pd.DataFrame],
                 on: str = "customer_id") -> pd.DataFrame:
    """Left-join churn label onto a customer-level DataFrame."""
    if churn is None or "churn_next_60d" not in churn.columns:
        return df
    label = churn[["customer_id", "churn_next_60d"]].drop_duplicates("customer_id")
    return df.merge(label, on=on, how="left")


def _to_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a numeric Series, coercing errors silently."""
    return pd.to_numeric(df[col], errors="coerce")


# ── Section 1 — Dataset Inventory ─────────────────────────────────────────────

def dataset_inventory(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a summary DataFrame of all loaded datasets."""
    rows = []
    for key, df in datasets.items():
        rows.append({
            "Dataset":      key,
            "Rows":         len(df),
            "Columns":      df.shape[1],
            "Mem_MB":       round(df.memory_usage(deep=True).sum() / 1e6, 2),
            "Null_cells":   int(df.isnull().sum().sum()),
            "Column_names": ", ".join(df.columns.tolist()),
        })
    inv = pd.DataFrame(rows)
    _save_table(inv, "dataset_inventory.csv")
    return inv


# ── Section 2 — Churn Overview (Chart 1) ──────────────────────────────────────

def plot_churn_overview(churn: pd.DataFrame, customers: pd.DataFrame) -> Path:
    """Pie chart of overall split + bar of churn rate by loyalty tier."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Churn Distribution Overview", fontsize=16, fontweight="bold")

    # Pie
    ax = axes[0]
    counts = _to_numeric_series(churn, "churn_next_60d").value_counts().sort_index()
    ax.pie(
        counts.values,
        labels=["Retained (0)", "Churned (1)"],
        colors=[PALETTE["success"], PALETTE["danger"]],
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 12},
    )
    ax.set_title("Overall Churn Split")

    # Bar — churn rate by loyalty tier
    ax = axes[1]
    merged = customers.merge(
        churn[["customer_id", "churn_next_60d"]].drop_duplicates("customer_id"),
        on="customer_id", how="left",
    )
    merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")
    tier_order = [t for t in ["None", "Silver", "Gold", "Platinum"]
                  if t in merged["loyalty_tier"].unique()]
    tier_churn = (
        merged.groupby("loyalty_tier")["churn_next_60d"]
        .mean().reindex(tier_order).dropna().mul(100)
    )
    bar_colors = [PALETTE["primary"], PALETTE["secondary"],
                  PALETTE["accent"], PALETTE["warning"]]
    bars = ax.bar(tier_churn.index, tier_churn.values,
                  color=bar_colors[:len(tier_churn)])
    ax.set_xlabel("Loyalty Tier")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("Churn Rate by Loyalty Tier")
    for bar, val in zip(bars, tier_churn.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5, f"{val:.1f}%",
                ha="center", fontsize=10)

    plt.tight_layout()
    return _savefig("01_churn_distribution.png")


# ── Section 3 — Customer Demographics (Chart 2) ───────────────────────────────

def plot_customer_demographics(customers: pd.DataFrame,
                               churn: Optional[pd.DataFrame]) -> Path:
    """Age group, city tier, acquisition channel, churn by age."""
    merged = _merge_churn(customers, churn)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Customer Demographics", fontsize=16, fontweight="bold")

    age_order = ["18-24", "25-34", "35-44", "45+"]

    # Age group counts
    ax = axes[0, 0]
    age_counts = merged["age_group"].value_counts().reindex(age_order).fillna(0)
    ax.bar(age_counts.index, age_counts.values, color=PALETTE["primary"])
    ax.set_title("Customers by Age Group")
    ax.set_xlabel("Age Group"); ax.set_ylabel("Count")

    # City tier
    ax = axes[0, 1]
    city_counts = merged["city_tier"].value_counts().sort_index()
    ax.bar(city_counts.index.astype(str), city_counts.values,
           color=PALETTE["secondary"])
    ax.set_title("Customers by City Tier")
    ax.set_xlabel("City Tier"); ax.set_ylabel("Count")

    # Acquisition channel
    ax = axes[1, 0]
    ch_counts = merged["acquisition_channel"].value_counts().head(8)
    ax.barh(ch_counts.index, ch_counts.values, color=PALETTE["accent"])
    ax.set_title("Top Acquisition Channels")
    ax.set_xlabel("Customers")

    # Churn rate by age group
    ax = axes[1, 1]
    if "churn_next_60d" in merged.columns:
        merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")
        churn_age = (
            merged.groupby("age_group")["churn_next_60d"]
            .mean().reindex(age_order).dropna().mul(100)
        )
        ax.bar(churn_age.index, churn_age.values, color=PALETTE["danger"])
        ax.set_title("Churn Rate by Age Group")
        ax.set_xlabel("Age Group"); ax.set_ylabel("Churn Rate (%)")
        for p in ax.patches:
            ax.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.3,
                    f"{p.get_height():.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    return _savefig("02_customer_demographics.png")


# ── Section 4 — Order Behaviour (Chart 3) ─────────────────────────────────────

def plot_order_behaviour(orders: pd.DataFrame,
                         churn: Optional[pd.DataFrame]) -> Path:
    """Order value, category mix, return rate, rating distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Order Behaviour Analysis", fontsize=16, fontweight="bold")

    # Gross amount histogram
    ax = axes[0, 0]
    vals = _to_numeric_series(orders, "gross_amount").dropna()
    ax.hist(vals, bins=50, color=PALETTE["primary"], edgecolor="white")
    ax.set_title("Distribution of Order Value (gross_amount)")
    ax.set_xlabel("Gross Amount (₹)"); ax.set_ylabel("Frequency")
    ax.axvline(vals.median(), color="red", linestyle="--",
               label=f"Median ₹{vals.median():.0f}")
    ax.legend()

    # Category mix
    ax = axes[0, 1]
    cat_counts = orders["category"].value_counts()
    ax.barh(cat_counts.index, cat_counts.values, color=PALETTE["secondary"])
    ax.set_title("Orders by Product Category")
    ax.set_xlabel("Number of Orders")

    # Return rate by category
    ax = axes[1, 0]
    orders["_ret"] = _to_numeric_series(orders, "returned")
    ret_rate = (orders.groupby("category")["_ret"]
                .mean().sort_values(ascending=False).mul(100))
    ax.barh(ret_rate.index, ret_rate.values, color=PALETTE["warning"])
    ax.set_title("Return Rate by Category (%)")
    ax.set_xlabel("Return Rate (%)")
    for p in ax.patches:
        ax.text(p.get_width() + 0.1, p.get_y() + p.get_height() / 2,
                f"{p.get_width():.1f}%", va="center", fontsize=9)
    orders.drop(columns=["_ret"], inplace=True)

    # Rating distribution
    ax = axes[1, 1]
    ratings = _to_numeric_series(orders, "rating").dropna()
    ax.hist(ratings, bins=5, range=(0.5, 5.5),
            color=PALETTE["accent"], edgecolor="white", rwidth=0.8)
    ax.set_title("Order Rating Distribution")
    ax.set_xlabel("Rating (1–5)"); ax.set_ylabel("Count")
    ax.set_xticks([1, 2, 3, 4, 5])

    plt.tight_layout()
    return _savefig("03_order_behaviour.png")


# ── Section 5 — RFM Features vs Churn (Chart 4) ───────────────────────────────

def plot_customer_order_features(orders: pd.DataFrame,
                                 churn: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Customer-level RFM aggregation and churn overlap histograms."""
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["gross_amount"] = _to_numeric_series(orders, "gross_amount")
    orders["returned"]     = _to_numeric_series(orders, "returned")
    orders["discount_pct"] = _to_numeric_series(orders, "discount_pct")
    orders["rating"]       = _to_numeric_series(orders, "rating")

    agg = orders.groupby("customer_id").agg(
        recency_days = ("order_date",  lambda x: (_SNAPSHOT - x.max()).days),
        frequency    = ("order_id",    "nunique"),
        monetary     = ("gross_amount","sum"),
        avg_rating   = ("rating",      "mean"),
        return_count = ("returned",    "sum"),
        avg_discount = ("discount_pct","mean"),
    ).reset_index()

    merged = _merge_churn(agg, churn)
    if "churn_next_60d" in merged.columns:
        merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("RFM Features vs Churn", fontsize=16, fontweight="bold")

    if "churn_next_60d" in merged.columns:
        for ax, col, title, xlabel in zip(
            axes,
            ["recency_days", "frequency", "monetary"],
            ["Recency vs Churn", "Frequency vs Churn", "Monetary vs Churn"],
            ["Days Since Last Order", "No. of Orders", "Total Spend (₹)"],
        ):
            churned  = merged.loc[merged["churn_next_60d"] == 1, col].dropna()
            retained = merged.loc[merged["churn_next_60d"] == 0, col].dropna()
            ax.hist([retained, churned], bins=30, stacked=False,
                    label=["Retained", "Churned"],
                    color=[PALETTE["success"], PALETTE["danger"]],
                    alpha=0.7)
            ax.set_title(title)
            ax.set_xlabel(xlabel); ax.set_ylabel("Count")
            ax.legend()

    plt.tight_layout()
    _savefig("04_rfm_vs_churn.png")
    _save_table(merged, "customer_order_agg.csv")
    return merged


# ── Section 6 — Support Tickets (Chart 5) ─────────────────────────────────────

def plot_support_analysis(tickets: pd.DataFrame,
                          churn: Optional[pd.DataFrame]) -> Path:
    """Issue type, sentiment, resolution hours, reopened rate."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Support Ticket Analysis", fontsize=16, fontweight="bold")

    # Issue type
    ax = axes[0, 0]
    issue_counts = tickets["issue_type"].value_counts()
    ax.barh(issue_counts.index, issue_counts.values, color=PALETTE["primary"])
    ax.set_title("Tickets by Issue Type")
    ax.set_xlabel("Ticket Count")

    # Sentiment distribution
    ax = axes[0, 1]
    sentiment = _to_numeric_series(tickets, "sentiment_score").dropna()
    ax.hist(sentiment, bins=30, color=PALETTE["secondary"], edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", label="Neutral (0)")
    ax.set_title("Sentiment Score Distribution")
    ax.set_xlabel("Sentiment Score  (−1 = Negative, +1 = Positive)")
    ax.legend()

    # Resolution hours (capped at P99)
    ax = axes[1, 0]
    rh = _to_numeric_series(tickets, "resolution_hours").dropna()
    p99 = rh.quantile(0.99)
    ax.hist(rh[rh <= p99], bins=40, color=PALETTE["warning"], edgecolor="white")
    ax.set_title("Resolution Hours Distribution (excl. top 1%)")
    ax.set_xlabel("Hours"); ax.set_ylabel("Frequency")

    # Reopened rate by issue type
    ax = axes[1, 1]
    tickets["_reopen"] = _to_numeric_series(tickets, "reopened")
    reopen_rate = (tickets.groupby("issue_type")["_reopen"]
                   .mean().sort_values(ascending=False).mul(100))
    ax.barh(reopen_rate.index, reopen_rate.values, color=PALETTE["danger"])
    ax.set_title("Ticket Reopened Rate by Issue Type (%)")
    ax.set_xlabel("Reopened Rate (%)")
    for p in ax.patches:
        ax.text(p.get_width() + 0.1, p.get_y() + p.get_height() / 2,
                f"{p.get_width():.1f}%", va="center", fontsize=9)
    tickets.drop(columns=["_reopen"], inplace=True)

    plt.tight_layout()
    return _savefig("05_support_analysis.png")


# ── Section 7 — Web Activity vs Churn (Chart 6) ───────────────────────────────

def plot_web_activity(web: pd.DataFrame,
                      churn: Optional[pd.DataFrame]) -> Path:
    """Sessions, views, cart adds, last-visit vs churn."""
    merged = _merge_churn(web, churn)
    if "churn_next_60d" in merged.columns:
        merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Web / App Activity (30-Day Snapshot) vs Churn",
                 fontsize=16, fontweight="bold")

    metrics = [
        ("sessions_30d",       "Sessions (30d)",        axes[0, 0]),
        ("product_views_30d",  "Product Views (30d)",   axes[0, 1]),
        ("cart_adds_30d",      "Cart Adds (30d)",       axes[1, 0]),
        ("last_visit_days_ago","Days Since Last Visit",  axes[1, 1]),
    ]

    if "churn_next_60d" in merged.columns:
        for col, xlabel, ax in metrics:
            if col not in merged.columns:
                continue
            churned  = merged.loc[merged["churn_next_60d"] == 1, col].dropna()
            retained = merged.loc[merged["churn_next_60d"] == 0, col].dropna()
            ax.hist([retained, churned], bins=30, stacked=False,
                    label=["Retained", "Churned"],
                    color=[PALETTE["success"], PALETTE["danger"]], alpha=0.7)
            ax.set_xlabel(xlabel); ax.set_ylabel("Count")
            ax.set_title(f"{xlabel} vs Churn")
            ax.legend()

    plt.tight_layout()
    return _savefig("06_web_activity_vs_churn.png")


# ── Section 8 — Signup Cohort Churn (Chart 7) ─────────────────────────────────

def plot_cohort_churn(customers: pd.DataFrame,
                      churn: Optional[pd.DataFrame]) -> Path:
    """Quarterly signup cohort vs churn rate bar chart."""
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")
    merged["signup_date"]    = pd.to_datetime(merged["signup_date"], errors="coerce")
    # Convert to quarter string BEFORE groupby to avoid Period groupby issues
    merged["signup_quarter"] = (merged["signup_date"]
                                .dt.to_period("Q")
                                .astype(str)
                                .where(merged["signup_date"].notna(), other=pd.NA))

    cohort = (merged.groupby("signup_quarter")["churn_next_60d"]
              .agg(churn_rate="mean", n="count")
              .reset_index())
    cohort["churn_rate"] = cohort["churn_rate"] * 100
    cohort = cohort[cohort["n"] >= 5].sort_values("signup_quarter")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(cohort["signup_quarter"], cohort["churn_rate"],
           color=PALETTE["primary"], alpha=0.85)
    ax.set_xlabel("Signup Quarter")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("Churn Rate by Signup Cohort (Quarterly)")
    ax.tick_params(axis="x", rotation=45)
    avg = cohort["churn_rate"].mean()
    ax.axhline(avg, color="red", linestyle="--", label=f"Avg {avg:.1f}%")
    ax.legend()

    plt.tight_layout()
    _save_table(cohort, "cohort_churn_rates.csv")
    return _savefig("07_cohort_churn.png")


# ── Section 9 — Category & Churn (Chart 8) ────────────────────────────────────

def plot_category_churn(customers: pd.DataFrame,
                        orders: pd.DataFrame,
                        churn: Optional[pd.DataFrame]) -> Path:
    """Churn rate by preferred_category and by skin_type."""
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Category & Churn", fontsize=16, fontweight="bold")

    # Preferred category
    ax = axes[0]
    pref_churn = (merged.groupby("preferred_category")["churn_next_60d"]
                  .mean().sort_values(ascending=False).mul(100))
    ax.barh(pref_churn.index, pref_churn.values, color=PALETTE["accent"])
    ax.set_title("Churn Rate by Preferred Category")
    ax.set_xlabel("Churn Rate (%)")
    for p in ax.patches:
        ax.text(p.get_width() + 0.2, p.get_y() + p.get_height() / 2,
                f"{p.get_width():.1f}%", va="center", fontsize=9)

    # Skin type
    ax = axes[1]
    skin_churn = (merged.groupby("skin_type")["churn_next_60d"]
                  .mean().sort_values(ascending=False).mul(100))
    ax.barh(skin_churn.index, skin_churn.values, color=PALETTE["secondary"])
    ax.set_title("Churn Rate by Skin Type")
    ax.set_xlabel("Churn Rate (%)")
    for p in ax.patches:
        ax.text(p.get_width() + 0.2, p.get_y() + p.get_height() / 2,
                f"{p.get_width():.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    return _savefig("08_category_churn.png")


# ── Section 10 — Correlation Heatmap (Chart 9) ────────────────────────────────

def plot_feature_correlations(customers: pd.DataFrame,
                              orders: pd.DataFrame,
                              web: pd.DataFrame,
                              tickets: pd.DataFrame,
                              churn: pd.DataFrame) -> Path:
    """Correlation of key features with churn_next_60d."""
    orders = orders.copy()
    orders["order_date"]   = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["gross_amount"] = _to_numeric_series(orders, "gross_amount")
    orders["discount_pct"] = _to_numeric_series(orders, "discount_pct")
    orders["returned"]     = _to_numeric_series(orders, "returned")

    order_agg = orders.groupby("customer_id").agg(
        recency   = ("order_date",   lambda x: (_SNAPSHOT - x.max()).days),
        frequency = ("order_id",     "nunique"),
        monetary  = ("gross_amount", "sum"),
        avg_disc  = ("discount_pct", "mean"),
        ret_rate  = ("returned",     "mean"),
    ).reset_index()

    tickets = tickets.copy()
    tickets["sentiment_score"] = _to_numeric_series(tickets, "sentiment_score")
    tickets["reopened"]        = _to_numeric_series(tickets, "reopened")

    ticket_agg = tickets.groupby("customer_id").agg(
        n_tickets   = ("ticket_id",       "nunique"),
        avg_sent    = ("sentiment_score",  "mean"),
        reopen_rate = ("reopened",         "mean"),
    ).reset_index()

    web_cols = ["customer_id", "sessions_30d", "product_views_30d",
                "cart_adds_30d", "last_visit_days_ago"]
    web_sel  = web[[c for c in web_cols if c in web.columns]].copy()

    churn_num = churn[["customer_id", "churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _to_numeric_series(churn_num, "churn_next_60d")

    base = (churn_num
            .merge(order_agg,  on="customer_id", how="left")
            .merge(ticket_agg, on="customer_id", how="left")
            .merge(web_sel,    on="customer_id", how="left"))

    numeric = base.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    if "churn_next_60d" not in numeric.columns:
        return _savefig("09_feature_correlations.png")

    corr = numeric.corr()[["churn_next_60d"]].drop("churn_next_60d")
    corr = corr.sort_values("churn_next_60d", ascending=False)

    fig, ax = plt.subplots(figsize=(5, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn_r",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation with Churn",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("")
    plt.tight_layout()
    return _savefig("09_feature_correlations.png")


# ── Section 11 — Discount Analysis (Chart 10) ─────────────────────────────────

def plot_discount_analysis(orders: pd.DataFrame,
                           churn: Optional[pd.DataFrame]) -> Path:
    """Discount distribution and avg discount by churn status."""
    orders = orders.copy()
    orders["discount_pct"] = _to_numeric_series(orders, "discount_pct")

    agg = orders.groupby("customer_id")["discount_pct"].mean().reset_index()
    agg.columns = ["customer_id", "avg_discount_pct"]
    merged = _merge_churn(agg, churn)
    if "churn_next_60d" in merged.columns:
        merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Discount Usage vs Churn", fontsize=16, fontweight="bold")

    # Box plot: avg discount by churn group
    ax = axes[0]
    if "churn_next_60d" in merged.columns:
        groups = [
            merged.loc[merged["churn_next_60d"] == 0, "avg_discount_pct"].dropna(),
            merged.loc[merged["churn_next_60d"] == 1, "avg_discount_pct"].dropna(),
        ]
        bp = ax.boxplot(groups, labels=["Retained", "Churned"], patch_artist=True)
        bp["boxes"][0].set_facecolor(PALETTE["success"])
        bp["boxes"][1].set_facecolor(PALETTE["danger"])
        ax.set_title("Avg Discount % by Churn Status")
        ax.set_ylabel("Avg Discount Pct")

    # Histogram of discount_pct across all orders
    ax = axes[1]
    bins_edges = [0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0]
    disc = orders["discount_pct"].dropna()
    disc = disc[(disc >= 0) & (disc <= 1)]
    ax.hist(disc, bins=bins_edges, color=PALETTE["primary"], edgecolor="white")
    ax.set_title("Discount Pct Distribution (All Orders)")
    ax.set_xlabel("Discount Pct"); ax.set_ylabel("Orders")
    ax.set_xticks(bins_edges)
    ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    return _savefig("10_discount_analysis.png")


# ── Hypotheses ─────────────────────────────────────────────────────────────────

def hypothesis_ticket_count_churn(tickets: pd.DataFrame,
                                  churn: pd.DataFrame) -> Path:
    """H1: Higher support ticket count → higher churn risk."""
    tkt_count = (tickets.groupby("customer_id")["ticket_id"]
                 .nunique().reset_index())
    tkt_count.columns = ["customer_id", "n_tickets"]

    # Customers with NO tickets: pull from churn and left-join
    all_customers = churn[["customer_id", "churn_next_60d"]].copy()
    all_customers["churn_next_60d"] = _to_numeric_series(all_customers, "churn_next_60d")
    merged = all_customers.merge(tkt_count, on="customer_id", how="left")
    merged["n_tickets"] = merged["n_tickets"].fillna(0).astype(int)

    bins   = [-1, 0, 1, 2, 3, 100]
    labels = ["0", "1", "2", "3", "4+"]
    merged["ticket_bucket"] = pd.cut(merged["n_tickets"], bins=bins, labels=labels)

    grp = (merged.groupby("ticket_bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index())
    grp["churn_rate"] *= 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(grp["ticket_bucket"].astype(str), grp["churn_rate"],
                  color=PALETTE["danger"])
    ax.set_xlabel("Number of Support Tickets")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("H1: More Support Tickets → Higher Churn Risk")
    for bar, (_, row) in zip(bars, grp.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{row['churn_rate']:.1f}%\n(n={row['n']})",
                ha="center", fontsize=9)
    plt.tight_layout()
    _save_table(grp, "h1_ticket_churn.csv")
    return _savefig("h1_ticket_count_churn.png")


def hypothesis_recency_churn(orders: pd.DataFrame,
                             churn: pd.DataFrame) -> Path:
    """H2: Longer since last order → higher churn."""
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    recency = (orders.groupby("customer_id")["order_date"]
               .max()
               .apply(lambda d: (_SNAPSHOT - d).days)
               .reset_index())
    recency.columns = ["customer_id", "recency_days"]

    churn_num = churn[["customer_id", "churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _to_numeric_series(churn_num, "churn_next_60d")
    merged = churn_num.merge(recency, on="customer_id", how="left")

    bins   = [0, 30, 60, 90, 180, 10_000]
    labels = ["≤30d", "31–60d", "61–90d", "91–180d", ">180d"]
    merged["recency_bucket"] = pd.cut(merged["recency_days"],
                                      bins=bins, labels=labels)

    grp = (merged.groupby("recency_bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index())
    grp["churn_rate"] *= 100

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(grp["recency_bucket"].astype(str), grp["churn_rate"],
                  color=PALETTE["warning"])
    ax.set_xlabel("Days Since Last Order")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("H2: Longer Recency → Higher Churn Risk")
    for bar, (_, row) in zip(bars, grp.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{row['churn_rate']:.1f}%\n(n={row['n']})",
                ha="center", fontsize=9)
    plt.tight_layout()
    _save_table(grp, "h2_recency_churn.csv")
    return _savefig("h2_recency_churn.png")


def hypothesis_loyalty_tier_churn(customers: pd.DataFrame,
                                  churn: pd.DataFrame) -> Path:
    """H3: Lower loyalty tier → higher churn."""
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _to_numeric_series(merged, "churn_next_60d")

    tier_order = [t for t in ["None", "Silver", "Gold", "Platinum"]
                  if t in merged["loyalty_tier"].unique()]
    grp = (merged.groupby("loyalty_tier")["churn_next_60d"]
           .agg(churn_rate="mean", n="count")
           .reindex(tier_order).reset_index()
           .dropna(subset=["churn_rate"]))
    grp["churn_rate"] *= 100

    colors = [PALETTE["danger"], PALETTE["warning"],
              PALETTE["success"], PALETTE["accent"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(grp["loyalty_tier"], grp["churn_rate"],
                  color=colors[:len(grp)])
    ax.set_xlabel("Loyalty Tier"); ax.set_ylabel("Churn Rate (%)")
    ax.set_title("H3: Non-Loyalty Customers Churn Most")
    for bar, (_, row) in zip(bars, grp.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{row['churn_rate']:.1f}%\n(n={int(row['n'])})",
                ha="center", fontsize=9)
    plt.tight_layout()
    _save_table(grp, "h3_loyalty_churn.csv")
    return _savefig("h3_loyalty_tier_churn.png")


def hypothesis_web_inactivity_churn(web: pd.DataFrame,
                                    churn: pd.DataFrame) -> Path:
    """H4: Longer since last web visit → higher churn."""
    merged = _merge_churn(web, churn)
    merged["churn_next_60d"]      = _to_numeric_series(merged, "churn_next_60d")
    merged["last_visit_days_ago"] = _to_numeric_series(merged, "last_visit_days_ago")

    bins   = [-1, 7, 14, 30, 45, 60, 10_000]
    labels = ["≤7d", "8–14d", "15–30d", "31–45d", "46–60d", ">60d"]
    merged["inactivity_bucket"] = pd.cut(merged["last_visit_days_ago"],
                                         bins=bins, labels=labels)

    grp = (merged.groupby("inactivity_bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index()
           .dropna(subset=["churn_rate"]))
    grp["churn_rate"] *= 100

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(grp["inactivity_bucket"].astype(str), grp["churn_rate"],
                  color=PALETTE["secondary"])
    ax.set_xlabel("Days Since Last Website / App Visit")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("H4: Web Inactivity Predicts Churn")
    for bar, (_, row) in zip(bars, grp.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{row['churn_rate']:.1f}%\n(n={row['n']})",
                ha="center", fontsize=9)
    plt.tight_layout()
    _save_table(grp, "h4_inactivity_churn.csv")
    return _savefig("h4_web_inactivity_churn.png")


def hypothesis_negative_sentiment_churn(tickets: pd.DataFrame,
                                        churn: pd.DataFrame) -> Path:
    """H5: Negative support sentiment → higher churn."""
    tickets = tickets.copy()
    tickets["sentiment_score"] = _to_numeric_series(tickets, "sentiment_score")

    sent_agg = (tickets.groupby("customer_id")["sentiment_score"]
                .mean().reset_index())
    sent_agg.columns = ["customer_id", "avg_sentiment"]

    churn_num = churn[["customer_id", "churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _to_numeric_series(churn_num, "churn_next_60d")
    merged = churn_num.merge(sent_agg, on="customer_id", how="left")

    bins   = [-1.01, -0.5, 0, 0.5, 1.01]
    labels = ["Very Negative\n(<-0.5)", "Negative\n(-0.5 to 0)",
              "Positive\n(0 to 0.5)", "Very Positive\n(>0.5)"]
    merged["sentiment_bucket"] = pd.cut(merged["avg_sentiment"],
                                        bins=bins, labels=labels)

    grp = (merged.groupby("sentiment_bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index()
           .dropna(subset=["churn_rate"]))
    grp["churn_rate"] *= 100

    colors = [PALETTE["danger"], PALETTE["warning"],
              PALETTE["success"], PALETTE["accent"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(grp["sentiment_bucket"].astype(str), grp["churn_rate"],
                  color=colors[:len(grp)])
    ax.set_xlabel("Average Support Sentiment Score")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("H5: Negative Support Sentiment → Higher Churn")
    for bar, (_, row) in zip(bars, grp.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{row['churn_rate']:.1f}%\n(n={row['n']})",
                ha="center", fontsize=9)
    plt.tight_layout()
    _save_table(grp, "h5_sentiment_churn.csv")
    return _savefig("h5_negative_sentiment_churn.png")
