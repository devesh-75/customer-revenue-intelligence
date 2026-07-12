"""
Generates a compact set of exploratory charts covering revenue trends,
category performance, customer behavior distributions, and churn.

Usage:
    python src/eda.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 120


def main():
    txns = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["transaction_date"])
    features = pd.read_csv(PROCESSED_DIR / "customer_features.csv")

    # 1. Monthly revenue and profit trend
    monthly = txns.set_index("transaction_date").resample("MS").agg(
        revenue=("revenue", "sum"), profit=("profit", "sum"))
    monthly = monthly[monthly.index < monthly.index.max()]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly.index, monthly["revenue"], label="Revenue", color="#2c7fb8")
    ax.plot(monthly.index, monthly["profit"], label="Profit", color="#31a354")
    ax.set_title("Monthly Revenue and Profit Trend")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "monthly_revenue_profit_trend.png")
    plt.close(fig)

    # 2. Revenue and profitability by category
    cat_summary = txns.groupby("product_category").agg(
        revenue=("revenue", "sum"), profit=("profit", "sum")).sort_values("revenue", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cat_summary))
    width = 0.35
    ax.bar(x - width / 2, cat_summary["revenue"], width, label="Revenue", color="#2c7fb8")
    ax.bar(x + width / 2, cat_summary["profit"], width, label="Profit", color="#31a354")
    ax.set_xticks(x)
    ax.set_xticklabels(cat_summary.index, rotation=30, ha="right")
    ax.set_title("Revenue and Profit by Product Category")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "revenue_profit_by_category.png")
    plt.close(fig)

    # 3. Purchase frequency distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(features["purchase_frequency"].clip(upper=features["purchase_frequency"].quantile(0.98)),
            bins=40, color="#756bb1")
    ax.set_title("Purchase Frequency Distribution (orders/month, 98th pct capped)")
    ax.set_xlabel("Purchase Frequency")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "purchase_frequency_distribution.png")
    plt.close(fig)

    # 4. Average order value distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    aov = features.loc[features["avg_order_value"] > 0, "avg_order_value"]
    ax.hist(aov.clip(upper=aov.quantile(0.98)), bins=40, color="#de2d26")
    ax.set_title("Average Order Value Distribution (98th pct capped)")
    ax.set_xlabel("Average Order Value")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "average_order_value_distribution.png")
    plt.close(fig)

    # 5. Acquisition channel performance
    channel_summary = features.groupby("customer_acquisition_channel").agg(
        avg_revenue=("total_revenue", "mean"), customers=("customer_id", "count")
    ).sort_values("avg_revenue", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(channel_summary.index, channel_summary["avg_revenue"], color="#fd8d3c")
    ax.set_title("Average Customer Revenue by Acquisition Channel")
    ax.set_xticks(range(len(channel_summary.index)))
    ax.set_xticklabels(channel_summary.index, rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "revenue_by_acquisition_channel.png")
    plt.close(fig)

    # 6. Revenue concentration (Pareto) among top customers
    cust_revenue = txns.groupby("customer_id")["revenue"].sum().sort_values(ascending=False)
    cum_share = (cust_revenue.cumsum() / cust_revenue.sum() * 100).values
    pct_customers = np.arange(1, len(cum_share) + 1) / len(cum_share) * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(pct_customers, cum_share, color="#3182bd")
    ax.axhline(80, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Revenue Concentration Among Customers (Pareto Curve)")
    ax.set_xlabel("% of Customers (ranked by revenue)")
    ax.set_ylabel("Cumulative % of Revenue")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "revenue_concentration_pareto.png")
    plt.close(fig)

    # 7. Churn distribution
    fig, ax = plt.subplots(figsize=(6, 5))
    churn_counts = features["churned"].value_counts().sort_index()
    ax.bar(["Retained", "Churned"], churn_counts.values, color=["#31a354", "#de2d26"])
    ax.set_title("Customer Churn Distribution")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "churn_distribution.png")
    plt.close(fig)

    # 8. Correlation heatmap of numeric features
    numeric_cols = ["total_orders", "total_revenue", "avg_order_value", "days_since_last_purchase",
                    "customer_tenure_days", "purchase_frequency", "returns_count",
                    "support_interactions", "engagement_score", "churned"]
    corr = features[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_yticklabels(numeric_cols, fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation Matrix: Behavioral Features")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "feature_correlation_heatmap.png")
    plt.close(fig)

    top10_share = cum_share[int(len(cum_share) * 0.1)]
    print(f"Top 10% of customers generate {top10_share:.1f}% of total revenue")
    print(f"Saved 8 charts to {CHARTS_DIR}")


if __name__ == "__main__":
    main()
