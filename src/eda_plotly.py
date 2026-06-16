"""
eda_plotly.py
-------------
All EDA charts using Plotly (pure Python, no DLLs needed).
Charts are saved as interactive HTML files to outputs/charts/.
Tables are saved as CSV to outputs/tables/.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

from .utils import charts_dir, tables_dir, get_logger

log = get_logger(__name__)

_SNAPSHOT = pd.Timestamp("2025-09-30")

# ── Colour palette ────────────────────────────────────────────────────────────
C = {
    "primary":   "#2563EB",
    "secondary": "#7C3AED",
    "accent":    "#F59E0B",
    "danger":    "#DC2626",
    "success":   "#16A34A",
    "warning":   "#EA580C",
    "neutral":   "#6B7280",
}
SEQ = [C["primary"], C["secondary"], C["accent"],
       C["danger"], C["success"], C["warning"], C["neutral"]]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _save(fig: go.Figure, name: str) -> Path:
    p = charts_dir() / name
    fig.write_html(str(p))
    log.info("Chart saved → %s", p.name)
    return p


def _csv(df: pd.DataFrame, name: str) -> Path:
    p = tables_dir() / name
    df.to_csv(p, index=False)
    return p


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _merge_churn(df: pd.DataFrame, churn: Optional[pd.DataFrame]) -> pd.DataFrame:
    if churn is None or "churn_next_60d" not in churn.columns:
        return df
    label = churn[["customer_id", "churn_next_60d"]].drop_duplicates("customer_id")
    return df.merge(label, on="customer_id", how="left")


# ── Dataset inventory ─────────────────────────────────────────────────────────

def dataset_inventory(datasets: dict) -> pd.DataFrame:
    rows = []
    for key, df in datasets.items():
        rows.append({
            "Dataset":    key,
            "Rows":       len(df),
            "Columns":    df.shape[1],
            "Mem_MB":     round(df.memory_usage(deep=True).sum() / 1e6, 2),
            "Null_cells": int(df.isnull().sum().sum()),
        })
    inv = pd.DataFrame(rows)
    _csv(inv, "dataset_inventory.csv")
    return inv


# ── Chart 1 — Churn overview ──────────────────────────────────────────────────

def plot_churn_overview(churn: pd.DataFrame, customers: pd.DataFrame) -> Path:
    churn = churn.copy()
    churn["churn_next_60d"] = _num(churn, "churn_next_60d")

    merged = customers.merge(
        churn[["customer_id", "churn_next_60d"]].drop_duplicates("customer_id"),
        on="customer_id", how="left"
    )
    tier_order = [t for t in ["None", "Silver", "Gold", "Platinum"]
                  if t in merged["loyalty_tier"].unique()]
    tier_churn = (merged.groupby("loyalty_tier")["churn_next_60d"]
                  .mean().reindex(tier_order).dropna().mul(100))

    counts = churn["churn_next_60d"].value_counts().sort_index()

    fig = make_subplots(rows=1, cols=2,
                        specs=[[{"type": "pie"}, {"type": "bar"}]],
                        subplot_titles=["Overall Churn Split",
                                        "Churn Rate by Loyalty Tier"])
    fig.add_trace(go.Pie(
        labels=["Retained", "Churned"],
        values=counts.values,
        marker_colors=[C["success"], C["danger"]],
        textinfo="percent+label",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=tier_churn.index.tolist(),
        y=tier_churn.values,
        marker_color=[C["primary"], C["secondary"], C["accent"], C["warning"]][:len(tier_churn)],
        text=[f"{v:.1f}%" for v in tier_churn.values],
        textposition="outside",
    ), row=1, col=2)
    fig.update_yaxes(title_text="Churn Rate (%)", row=1, col=2)
    fig.update_layout(title="Churn Distribution Overview",
                      showlegend=False, template="plotly_white", height=450)
    return _save(fig, "01_churn_distribution.html")


# ── Chart 2 — Customer demographics ──────────────────────────────────────────

def plot_customer_demographics(customers: pd.DataFrame,
                               churn: Optional[pd.DataFrame]) -> Path:
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")
    age_order = ["18-24", "25-34", "35-44", "45+"]

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Customers by Age Group",
                                        "Customers by City Tier",
                                        "Top Acquisition Channels",
                                        "Churn Rate by Age Group"])

    # Age group count
    age_c = merged["age_group"].value_counts().reindex(age_order).fillna(0)
    fig.add_trace(go.Bar(x=age_c.index.tolist(), y=age_c.values,
                         marker_color=C["primary"], showlegend=False), row=1, col=1)

    # City tier count
    city_c = merged["city_tier"].value_counts().sort_index()
    fig.add_trace(go.Bar(x=city_c.index.astype(str).tolist(), y=city_c.values,
                         marker_color=C["secondary"], showlegend=False), row=1, col=2)

    # Acquisition channel
    ch = merged["acquisition_channel"].value_counts().head(8)
    fig.add_trace(go.Bar(x=ch.values, y=ch.index.tolist(), orientation="h",
                         marker_color=C["accent"], showlegend=False), row=2, col=1)

    # Churn by age group
    churn_age = (merged.groupby("age_group")["churn_next_60d"]
                 .mean().reindex(age_order).dropna().mul(100))
    fig.add_trace(go.Bar(x=churn_age.index.tolist(), y=churn_age.values,
                         marker_color=C["danger"],
                         text=[f"{v:.1f}%" for v in churn_age.values],
                         textposition="outside", showlegend=False), row=2, col=2)

    fig.update_layout(title="Customer Demographics", template="plotly_white", height=700)
    return _save(fig, "02_customer_demographics.html")


# ── Chart 3 — Order behaviour ─────────────────────────────────────────────────

def plot_order_behaviour(orders: pd.DataFrame,
                         churn: Optional[pd.DataFrame]) -> Path:
    orders = orders.copy()
    orders["gross_amount"] = _num(orders, "gross_amount")
    orders["returned"]     = _num(orders, "returned")
    orders["rating"]       = _num(orders, "rating")

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Order Value Distribution",
                                        "Orders by Category",
                                        "Return Rate by Category (%)",
                                        "Rating Distribution"])

    # Gross amount histogram
    vals = orders["gross_amount"].dropna()
    fig.add_trace(go.Histogram(x=vals, nbinsx=50, marker_color=C["primary"],
                               showlegend=False), row=1, col=1)

    # Category
    cat_c = orders["category"].value_counts()
    fig.add_trace(go.Bar(x=cat_c.values, y=cat_c.index.tolist(), orientation="h",
                         marker_color=C["secondary"], showlegend=False), row=1, col=2)

    # Return rate
    ret = orders.groupby("category")["returned"].mean().sort_values(ascending=True).mul(100)
    fig.add_trace(go.Bar(x=ret.values, y=ret.index.tolist(), orientation="h",
                         marker_color=C["warning"],
                         text=[f"{v:.1f}%" for v in ret.values],
                         textposition="outside", showlegend=False), row=2, col=1)

    # Rating
    ratings = orders["rating"].dropna()
    fig.add_trace(go.Histogram(x=ratings, nbinsx=5, marker_color=C["accent"],
                               showlegend=False), row=2, col=2)

    fig.update_layout(title="Order Behaviour Analysis",
                      template="plotly_white", height=700)
    return _save(fig, "03_order_behaviour.html")


# ── Chart 4 — RFM vs churn ────────────────────────────────────────────────────

def plot_customer_order_features(orders: pd.DataFrame,
                                 churn: Optional[pd.DataFrame]) -> pd.DataFrame:
    orders = orders.copy()
    orders["order_date"]   = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["gross_amount"] = _num(orders, "gross_amount")
    orders["returned"]     = _num(orders, "returned")
    orders["discount_pct"] = _num(orders, "discount_pct")
    orders["rating"]       = _num(orders, "rating")

    agg = orders.groupby("customer_id").agg(
        recency_days = ("order_date",   lambda x: (_SNAPSHOT - x.max()).days),
        frequency    = ("order_id",     "nunique"),
        monetary     = ("gross_amount", "sum"),
        avg_rating   = ("rating",       "mean"),
        return_count = ("returned",     "sum"),
        avg_discount = ("discount_pct", "mean"),
    ).reset_index()

    merged = _merge_churn(agg, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Recency vs Churn",
                                        "Frequency vs Churn",
                                        "Monetary vs Churn"])
    cols_info = [
        ("recency_days", "Days Since Last Order"),
        ("frequency",    "Number of Orders"),
        ("monetary",     "Total Spend (₹)"),
    ]
    for i, (col, xlabel) in enumerate(cols_info, 1):
        for label, val, colour in [("Retained", 0, C["success"]),
                                   ("Churned",  1, C["danger"])]:
            subset = merged[merged["churn_next_60d"] == val][col].dropna()
            fig.add_trace(go.Histogram(x=subset, name=label,
                                       marker_color=colour, opacity=0.7,
                                       showlegend=(i == 1)), row=1, col=i)
        fig.update_xaxes(title_text=xlabel, row=1, col=i)

    fig.update_layout(title="RFM Features vs Churn", barmode="overlay",
                      template="plotly_white", height=450)
    _csv(merged, "customer_order_agg.csv")
    _save(fig, "04_rfm_vs_churn.html")
    return merged


# ── Chart 5 — Support tickets ─────────────────────────────────────────────────

def plot_support_analysis(tickets: pd.DataFrame,
                          churn: Optional[pd.DataFrame]) -> Path:
    tickets = tickets.copy()
    tickets["sentiment_score"]  = _num(tickets, "sentiment_score")
    tickets["resolution_hours"] = _num(tickets, "resolution_hours")
    tickets["reopened"]         = _num(tickets, "reopened")

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Tickets by Issue Type",
                                        "Sentiment Score Distribution",
                                        "Resolution Hours (excl. top 1%)",
                                        "Reopened Rate by Issue Type (%)"])

    issue_c = tickets["issue_type"].value_counts()
    fig.add_trace(go.Bar(x=issue_c.values, y=issue_c.index.tolist(),
                         orientation="h", marker_color=C["primary"],
                         showlegend=False), row=1, col=1)

    sent = tickets["sentiment_score"].dropna()
    fig.add_trace(go.Histogram(x=sent, nbinsx=30, marker_color=C["secondary"],
                               showlegend=False), row=1, col=2)
    fig.add_vline(x=0, line_dash="dash", line_color="red", row=1, col=2)

    rh = tickets["resolution_hours"].dropna()
    p99 = rh.quantile(0.99)
    fig.add_trace(go.Histogram(x=rh[rh <= p99], nbinsx=40,
                               marker_color=C["warning"], showlegend=False),
                  row=2, col=1)

    reopen = tickets.groupby("issue_type")["reopened"].mean().sort_values().mul(100)
    fig.add_trace(go.Bar(x=reopen.values, y=reopen.index.tolist(),
                         orientation="h", marker_color=C["danger"],
                         text=[f"{v:.1f}%" for v in reopen.values],
                         textposition="outside", showlegend=False), row=2, col=2)

    fig.update_layout(title="Support Ticket Analysis",
                      template="plotly_white", height=700)
    return _save(fig, "05_support_analysis.html")


# ── Chart 6 — Web activity vs churn ──────────────────────────────────────────

def plot_web_activity(web: pd.DataFrame, churn: Optional[pd.DataFrame]) -> Path:
    merged = _merge_churn(web, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Sessions (30d) vs Churn",
                                        "Product Views (30d) vs Churn",
                                        "Cart Adds (30d) vs Churn",
                                        "Days Since Last Visit vs Churn"])
    cols_info = [
        ("sessions_30d",       (1, 1)),
        ("product_views_30d",  (1, 2)),
        ("cart_adds_30d",      (2, 1)),
        ("last_visit_days_ago",(2, 2)),
    ]
    first = True
    for col, (r, c) in cols_info:
        if col not in merged.columns:
            continue
        for label, val, colour in [("Retained", 0, C["success"]),
                                   ("Churned",  1, C["danger"])]:
            subset = merged[merged["churn_next_60d"] == val][col].dropna()
            fig.add_trace(go.Histogram(x=subset, name=label,
                                       marker_color=colour, opacity=0.7,
                                       showlegend=first), row=r, col=c)
        first = False

    fig.update_layout(title="Web / App Activity (30-Day Snapshot) vs Churn",
                      barmode="overlay", template="plotly_white", height=700)
    return _save(fig, "06_web_activity_vs_churn.html")


# ── Chart 7 — Cohort churn ────────────────────────────────────────────────────

def plot_cohort_churn(customers: pd.DataFrame,
                      churn: Optional[pd.DataFrame]) -> Path:
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")
    merged["signup_date"]    = pd.to_datetime(merged["signup_date"], errors="coerce")
    merged["signup_quarter"] = (merged["signup_date"].dt.to_period("Q")
                                .astype(str)
                                .where(merged["signup_date"].notna(), other=pd.NA))

    cohort = (merged.groupby("signup_quarter")["churn_next_60d"]
              .agg(churn_rate="mean", n="count").reset_index())
    cohort["churn_rate"] = cohort["churn_rate"] * 100
    cohort = cohort[cohort["n"] >= 5].sort_values("signup_quarter")
    avg = cohort["churn_rate"].mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(x=cohort["signup_quarter"], y=cohort["churn_rate"],
                         marker_color=C["primary"],
                         text=[f"{v:.1f}%" for v in cohort["churn_rate"]],
                         textposition="outside"))
    fig.add_hline(y=avg, line_dash="dash", line_color="red",
                  annotation_text=f"Avg {avg:.1f}%")
    fig.update_layout(title="Churn Rate by Signup Cohort (Quarterly)",
                      xaxis_title="Signup Quarter",
                      yaxis_title="Churn Rate (%)",
                      template="plotly_white", height=450)
    _csv(cohort, "cohort_churn_rates.csv")
    return _save(fig, "07_cohort_churn.html")


# ── Chart 8 — Category churn ──────────────────────────────────────────────────

def plot_category_churn(customers: pd.DataFrame,
                        orders: pd.DataFrame,
                        churn: Optional[pd.DataFrame]) -> Path:
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")

    pref = (merged.groupby("preferred_category")["churn_next_60d"]
            .mean().sort_values(ascending=True).mul(100))
    skin = (merged.groupby("skin_type")["churn_next_60d"]
            .mean().sort_values(ascending=True).mul(100))

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Churn Rate by Preferred Category",
                                        "Churn Rate by Skin Type"])
    fig.add_trace(go.Bar(x=pref.values, y=pref.index.tolist(), orientation="h",
                         marker_color=C["accent"],
                         text=[f"{v:.1f}%" for v in pref.values],
                         textposition="outside", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=skin.values, y=skin.index.tolist(), orientation="h",
                         marker_color=C["secondary"],
                         text=[f"{v:.1f}%" for v in skin.values],
                         textposition="outside", showlegend=False), row=1, col=2)

    fig.update_layout(title="Category & Churn", template="plotly_white", height=500)
    return _save(fig, "08_category_churn.html")


# ── Chart 9 — Feature correlation ────────────────────────────────────────────

def plot_feature_correlations(customers: pd.DataFrame,
                              orders: pd.DataFrame,
                              web: pd.DataFrame,
                              tickets: pd.DataFrame,
                              churn: pd.DataFrame) -> Path:
    orders = orders.copy()
    orders["order_date"]   = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["gross_amount"] = _num(orders, "gross_amount")
    orders["discount_pct"] = _num(orders, "discount_pct")
    orders["returned"]     = _num(orders, "returned")

    order_agg = orders.groupby("customer_id").agg(
        recency   = ("order_date",   lambda x: (_SNAPSHOT - x.max()).days),
        frequency = ("order_id",     "nunique"),
        monetary  = ("gross_amount", "sum"),
        avg_disc  = ("discount_pct", "mean"),
        ret_rate  = ("returned",     "mean"),
    ).reset_index()

    tickets = tickets.copy()
    tickets["sentiment_score"] = _num(tickets, "sentiment_score")
    tickets["reopened"]        = _num(tickets, "reopened")

    ticket_agg = tickets.groupby("customer_id").agg(
        n_tickets   = ("ticket_id",      "nunique"),
        avg_sent    = ("sentiment_score", "mean"),
        reopen_rate = ("reopened",        "mean"),
    ).reset_index()

    web_cols = ["customer_id", "sessions_30d", "product_views_30d",
                "cart_adds_30d", "last_visit_days_ago"]
    web_sel  = web[[c for c in web_cols if c in web.columns]].copy()

    churn_num = churn[["customer_id", "churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _num(churn_num, "churn_next_60d")

    base = (churn_num
            .merge(order_agg,  on="customer_id", how="left")
            .merge(ticket_agg, on="customer_id", how="left")
            .merge(web_sel,    on="customer_id", how="left"))

    numeric = base.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    if "churn_next_60d" not in numeric.columns:
        return charts_dir() / "09_feature_correlations.html"

    corr = (numeric.corr()[["churn_next_60d"]]
            .drop("churn_next_60d")
            .sort_values("churn_next_60d", ascending=False))

    fig = go.Figure(go.Bar(
        x=corr["churn_next_60d"].values,
        y=corr.index.tolist(),
        orientation="h",
        marker_color=[C["danger"] if v > 0 else C["success"]
                      for v in corr["churn_next_60d"].values],
        text=[f"{v:.3f}" for v in corr["churn_next_60d"].values],
        textposition="outside",
    ))
    fig.update_layout(title="Feature Correlation with Churn",
                      xaxis_title="Pearson Correlation",
                      template="plotly_white", height=550)
    return _save(fig, "09_feature_correlations.html")


# ── Chart 10 — Discount analysis ──────────────────────────────────────────────

def plot_discount_analysis(orders: pd.DataFrame,
                           churn: Optional[pd.DataFrame]) -> Path:
    orders = orders.copy()
    orders["discount_pct"] = _num(orders, "discount_pct")

    agg = orders.groupby("customer_id")["discount_pct"].mean().reset_index()
    agg.columns = ["customer_id", "avg_discount_pct"]
    merged = _merge_churn(agg, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")

    retained = merged[merged["churn_next_60d"] == 0]["avg_discount_pct"].dropna()
    churned  = merged[merged["churn_next_60d"] == 1]["avg_discount_pct"].dropna()

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Avg Discount % by Churn Status",
                                        "Discount Distribution (All Orders)"])
    fig.add_trace(go.Box(y=retained, name="Retained",
                         marker_color=C["success"], showlegend=False), row=1, col=1)
    fig.add_trace(go.Box(y=churned,  name="Churned",
                         marker_color=C["danger"],  showlegend=False), row=1, col=1)

    disc = orders["discount_pct"].dropna()
    disc = disc[(disc >= 0) & (disc <= 1)]
    fig.add_trace(go.Histogram(x=disc, nbinsx=20, marker_color=C["primary"],
                               showlegend=False), row=1, col=2)

    fig.update_layout(title="Discount Usage vs Churn",
                      template="plotly_white", height=450)
    return _save(fig, "10_discount_analysis.html")


# ── Hypotheses ────────────────────────────────────────────────────────────────

def hypothesis_ticket_count_churn(tickets: pd.DataFrame,
                                  churn: pd.DataFrame) -> Path:
    tkt = tickets.groupby("customer_id")["ticket_id"].nunique().reset_index()
    tkt.columns = ["customer_id", "n_tickets"]

    churn_num = churn[["customer_id", "churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _num(churn_num, "churn_next_60d")
    merged = churn_num.merge(tkt, on="customer_id", how="left")
    merged["n_tickets"] = merged["n_tickets"].fillna(0).astype(int)

    merged["bucket"] = pd.cut(merged["n_tickets"], bins=[-1,0,1,2,3,100],
                              labels=["0","1","2","3","4+"])
    grp = (merged.groupby("bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index())
    grp["churn_rate"] *= 100

    fig = go.Figure(go.Bar(
        x=grp["bucket"].astype(str), y=grp["churn_rate"],
        marker_color=C["danger"],
        text=[f"{r:.1f}%<br>(n={n})" for r, n in zip(grp["churn_rate"], grp["n"])],
        textposition="outside",
    ))
    fig.update_layout(
        title="H1: More Support Tickets → Higher Churn Risk",
        xaxis_title="Number of Support Tickets",
        yaxis_title="Churn Rate (%)",
        template="plotly_white", height=450,
    )
    _csv(grp, "h1_ticket_churn.csv")
    return _save(fig, "h1_ticket_count_churn.html")


def hypothesis_recency_churn(orders: pd.DataFrame, churn: pd.DataFrame) -> Path:
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    recency = (orders.groupby("customer_id")["order_date"]
               .max().apply(lambda d: (_SNAPSHOT - d).days).reset_index())
    recency.columns = ["customer_id", "recency_days"]

    churn_num = churn[["customer_id","churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _num(churn_num, "churn_next_60d")
    merged = churn_num.merge(recency, on="customer_id", how="left")

    merged["bucket"] = pd.cut(merged["recency_days"],
                              bins=[0,30,60,90,180,10_000],
                              labels=["≤30d","31–60d","61–90d","91–180d",">180d"])
    grp = (merged.groupby("bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index())
    grp["churn_rate"] *= 100

    fig = go.Figure(go.Bar(
        x=grp["bucket"].astype(str), y=grp["churn_rate"],
        marker_color=C["warning"],
        text=[f"{r:.1f}%<br>(n={n})" for r, n in zip(grp["churn_rate"], grp["n"])],
        textposition="outside",
    ))
    fig.update_layout(
        title="H2: Longer Recency → Higher Churn Risk",
        xaxis_title="Days Since Last Order", yaxis_title="Churn Rate (%)",
        template="plotly_white", height=450,
    )
    _csv(grp, "h2_recency_churn.csv")
    return _save(fig, "h2_recency_churn.html")


def hypothesis_loyalty_tier_churn(customers: pd.DataFrame,
                                  churn: pd.DataFrame) -> Path:
    merged = _merge_churn(customers, churn)
    merged["churn_next_60d"] = _num(merged, "churn_next_60d")
    tier_order = [t for t in ["None","Silver","Gold","Platinum"]
                  if t in merged["loyalty_tier"].unique()]
    grp = (merged.groupby("loyalty_tier")["churn_next_60d"]
           .agg(churn_rate="mean", n="count")
           .reindex(tier_order).reset_index().dropna(subset=["churn_rate"]))
    grp["churn_rate"] *= 100

    colors = [C["danger"], C["warning"], C["success"], C["accent"]]
    fig = go.Figure(go.Bar(
        x=grp["loyalty_tier"], y=grp["churn_rate"],
        marker_color=colors[:len(grp)],
        text=[f"{r:.1f}%<br>(n={int(n)})"
              for r, n in zip(grp["churn_rate"], grp["n"])],
        textposition="outside",
    ))
    fig.update_layout(
        title="H3: Non-Loyalty Customers Churn Most",
        xaxis_title="Loyalty Tier", yaxis_title="Churn Rate (%)",
        template="plotly_white", height=450,
    )
    _csv(grp, "h3_loyalty_churn.csv")
    return _save(fig, "h3_loyalty_tier_churn.html")


def hypothesis_web_inactivity_churn(web: pd.DataFrame,
                                    churn: pd.DataFrame) -> Path:
    merged = _merge_churn(web, churn)
    merged["churn_next_60d"]      = _num(merged, "churn_next_60d")
    merged["last_visit_days_ago"] = _num(merged, "last_visit_days_ago")

    merged["bucket"] = pd.cut(merged["last_visit_days_ago"],
                              bins=[-1,7,14,30,45,60,10_000],
                              labels=["≤7d","8–14d","15–30d","31–45d","46–60d",">60d"])
    grp = (merged.groupby("bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index()
           .dropna(subset=["churn_rate"]))
    grp["churn_rate"] *= 100

    fig = go.Figure(go.Bar(
        x=grp["bucket"].astype(str), y=grp["churn_rate"],
        marker_color=C["secondary"],
        text=[f"{r:.1f}%<br>(n={n})" for r, n in zip(grp["churn_rate"], grp["n"])],
        textposition="outside",
    ))
    fig.update_layout(
        title="H4: Web Inactivity Predicts Churn",
        xaxis_title="Days Since Last Visit", yaxis_title="Churn Rate (%)",
        template="plotly_white", height=450,
    )
    _csv(grp, "h4_inactivity_churn.csv")
    return _save(fig, "h4_web_inactivity_churn.html")


def hypothesis_negative_sentiment_churn(tickets: pd.DataFrame,
                                        churn: pd.DataFrame) -> Path:
    tickets = tickets.copy()
    tickets["sentiment_score"] = _num(tickets, "sentiment_score")

    sent_agg = tickets.groupby("customer_id")["sentiment_score"].mean().reset_index()
    sent_agg.columns = ["customer_id", "avg_sentiment"]

    churn_num = churn[["customer_id","churn_next_60d"]].copy()
    churn_num["churn_next_60d"] = _num(churn_num, "churn_next_60d")
    merged = churn_num.merge(sent_agg, on="customer_id", how="left")

    merged["bucket"] = pd.cut(merged["avg_sentiment"],
                              bins=[-1.01,-0.5,0,0.5,1.01],
                              labels=["Very Neg\n(<-0.5)","Negative\n(-0.5–0)",
                                      "Positive\n(0–0.5)","Very Pos\n(>0.5)"])
    grp = (merged.groupby("bucket", observed=True)["churn_next_60d"]
           .agg(churn_rate="mean", n="count").reset_index()
           .dropna(subset=["churn_rate"]))
    grp["churn_rate"] *= 100

    colors = [C["danger"], C["warning"], C["success"], C["accent"]]
    fig = go.Figure(go.Bar(
        x=grp["bucket"].astype(str), y=grp["churn_rate"],
        marker_color=colors[:len(grp)],
        text=[f"{r:.1f}%<br>(n={n})" for r, n in zip(grp["churn_rate"], grp["n"])],
        textposition="outside",
    ))
    fig.update_layout(
        title="H5: Negative Support Sentiment → Higher Churn",
        xaxis_title="Avg Sentiment Score", yaxis_title="Churn Rate (%)",
        template="plotly_white", height=450,
    )
    _csv(grp, "h5_sentiment_churn.csv")
    return _save(fig, "h5_negative_sentiment_churn.html")


# ── Master runner ─────────────────────────────────────────────────────────────

def run_all_eda(customers, orders, tickets, web, churn):
    from .data_loader import load_datasets
    datasets = {
        "customers": customers, "orders": orders,
        "tickets": tickets, "web_events": web, "churn_labels": churn,
    }

    print("  Generating dataset inventory...")
    dataset_inventory(datasets)

    print("  Chart 01 — Churn overview")
    plot_churn_overview(churn, customers)

    print("  Chart 02 — Customer demographics")
    plot_customer_demographics(customers, churn)

    print("  Chart 03 — Order behaviour")
    plot_order_behaviour(orders, churn)

    print("  Chart 04 — RFM vs churn")
    plot_customer_order_features(orders, churn)

    print("  Chart 05 — Support analysis")
    plot_support_analysis(tickets, churn)

    print("  Chart 06 — Web activity")
    plot_web_activity(web, churn)

    print("  Chart 07 — Cohort churn")
    plot_cohort_churn(customers, churn)

    print("  Chart 08 — Category churn")
    plot_category_churn(customers, orders, churn)

    print("  Chart 09 — Feature correlations")
    plot_feature_correlations(customers, orders, web, tickets, churn)

    print("  Chart 10 — Discount analysis")
    plot_discount_analysis(orders, churn)

    print("  H1 — Ticket count vs churn")
    hypothesis_ticket_count_churn(tickets, churn)

    print("  H2 — Recency vs churn")
    hypothesis_recency_churn(orders, churn)

    print("  H3 — Loyalty tier vs churn")
    hypothesis_loyalty_tier_churn(customers, churn)

    print("  H4 — Web inactivity vs churn")
    hypothesis_web_inactivity_churn(web, churn)

    print("  H5 — Sentiment vs churn")
    hypothesis_negative_sentiment_churn(tickets, churn)

    print("  ✓ All charts and tables saved.")
