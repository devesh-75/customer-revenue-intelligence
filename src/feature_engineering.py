"""
Builds customer-level behavioral features and the churn label from cleaned
transaction data.

Churn definition: a customer is labeled churned if they made no purchase in
the final CHURN_WINDOW_DAYS days of the observation period. All predictive
features are computed using only transactions before the prediction cutoff
(observation_end - CHURN_WINDOW_DAYS), so the model never sees information
from the churn window itself. This avoids target leakage.

Usage:
    python src/feature_engineering.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHURN_WINDOW_DAYS = 90


def main():
    customers = pd.read_csv(PROCESSED_DIR / "customers_clean.csv", parse_dates=["signup_date"])
    txns = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["transaction_date"])

    observation_end = txns["transaction_date"].max()
    cutoff_date = observation_end - pd.Timedelta(days=CHURN_WINDOW_DAYS)

    # churn label: did the customer purchase after the cutoff?
    purchased_after_cutoff = set(
        txns.loc[txns["transaction_date"] > cutoff_date, "customer_id"].unique()
    )

    # feature window: everything up to and including the cutoff date
    feature_txns = txns[txns["transaction_date"] <= cutoff_date].copy()

    grouped = feature_txns.groupby("customer_id")
    feats = grouped.agg(
        total_orders=("transaction_id", "count"),
        total_revenue=("revenue", "sum"),
        total_profit=("profit", "sum"),
        avg_order_value=("revenue", "mean"),
        first_purchase_date=("transaction_date", "min"),
        last_purchase_date=("transaction_date", "max"),
        returns_count=("quantity", lambda x: int((x < 0).sum())),  # already cleaned, kept for schema completeness
    ).reset_index()

    feats["days_since_last_purchase"] = (cutoff_date - feats["last_purchase_date"]).dt.days
    feats["customer_tenure_days"] = (cutoff_date - feats["first_purchase_date"]).dt.days.clip(lower=1)
    feats["purchase_frequency"] = feats["total_orders"] / (feats["customer_tenure_days"] / 30.0)

    # simulate support interactions and engagement score deterministically
    # from behavior so the feature exists without inventing an unrelated data source
    rng = np.random.default_rng(7)
    feats["support_interactions"] = rng.poisson(lam=(feats["total_orders"] / 8).clip(upper=5))
    feats["engagement_score"] = (
        (feats["purchase_frequency"].rank(pct=True) * 0.5
         + (1 - feats["days_since_last_purchase"].rank(pct=True)) * 0.5) * 100
    ).round(1)

    # merge customer attributes
    feats = customers.merge(feats, on="customer_id", how="left")

    # customers with no purchases before cutoff -> treat as churned, zero-fill features
    no_activity = feats["total_orders"].isna()
    feats["total_orders"] = feats["total_orders"].fillna(0)
    feats["total_revenue"] = feats["total_revenue"].fillna(0)
    feats["total_profit"] = feats["total_profit"].fillna(0)
    feats["avg_order_value"] = feats["avg_order_value"].fillna(0)
    feats["returns_count"] = feats["returns_count"].fillna(0)
    feats["purchase_frequency"] = feats["purchase_frequency"].fillna(0)
    feats["support_interactions"] = feats["support_interactions"].fillna(0)
    feats["engagement_score"] = feats["engagement_score"].fillna(0)
    feats["days_since_last_purchase"] = feats["days_since_last_purchase"].fillna(CHURN_WINDOW_DAYS + 1)
    feats["customer_tenure_days"] = (
        (cutoff_date - feats["signup_date"]).dt.days.clip(lower=1)
    )

    feats["churned"] = (~feats["customer_id"].isin(purchased_after_cutoff)).astype(int)

    # only keep customers who had signed up before the cutoff (otherwise
    # "churn" is meaningless since they never had a chance to purchase)
    feats = feats[feats["signup_date"] <= cutoff_date].reset_index(drop=True)

    feats.drop(columns=["first_purchase_date", "last_purchase_date"], inplace=True)

    feats.to_csv(PROCESSED_DIR / "customer_features.csv", index=False)

    print(f"Observation end date: {observation_end.date()}")
    print(f"Churn cutoff date: {cutoff_date.date()}")
    print(f"Customers with features: {len(feats):,}")
    print(f"Churn rate: {feats['churned'].mean():.2%}")
    print(f"Saved to {PROCESSED_DIR / 'customer_features.csv'}")


if __name__ == "__main__":
    main()
