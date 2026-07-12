"""
Computes Recency, Frequency, Monetary scores for every customer and assigns
a business-friendly segment label.

Usage:
    python src/rfm_analysis.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"


def score_quintile(series, ascending):
    """Score 1-5 using quintiles; ascending=False means higher raw value -> higher score."""
    ranks = series.rank(pct=True, method="first")
    if ascending:
        # lower raw value should earn a higher score (e.g. fewer days since last purchase)
        ranks = 1 - ranks
    return np.ceil(ranks * 5).clip(1, 5).astype(int)


def assign_segment(row):
    r, f, m = row["r_score"], row["f_score"], row["m_score"]
    rfm_avg = (r + f + m) / 3

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 4 and m >= 3:
        return "Loyal Customers"
    if r >= 4 and f <= 2:
        return "New Customers"
    if r >= 3 and f >= 3 and m >= 2:
        return "Potential Loyalists"
    if r <= 2 and f >= 4 and m >= 4:
        return "Cannot Lose Them"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r <= 2 and f <= 2 and m <= 2:
        return "Lost"
    if rfm_avg <= 2.5:
        return "Hibernating"
    return "Potential Loyalists"


def main():
    txns = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["transaction_date"])
    reference_date = txns["transaction_date"].max() + pd.Timedelta(days=1)

    rfm = txns.groupby("customer_id").agg(
        recency=("transaction_date", lambda x: (reference_date - x.max()).days),
        frequency=("transaction_id", "count"),
        monetary=("revenue", "sum"),
    ).reset_index()

    rfm["r_score"] = score_quintile(rfm["recency"], ascending=True)   # fewer days = better
    rfm["f_score"] = score_quintile(rfm["frequency"], ascending=False)
    rfm["m_score"] = score_quintile(rfm["monetary"], ascending=False)
    rfm["rfm_score"] = rfm["r_score"].astype(str) + rfm["f_score"].astype(str) + rfm["m_score"].astype(str)

    rfm["segment"] = rfm.apply(assign_segment, axis=1)

    rfm.to_csv(PROCESSED_DIR / "rfm_segments.csv", index=False)

    summary = rfm.groupby("segment").agg(
        customer_count=("customer_id", "count"),
        total_revenue=("monetary", "sum"),
        avg_customer_value=("monetary", "mean"),
    ).sort_values("total_revenue", ascending=False)
    summary["revenue_share_pct"] = (summary["total_revenue"] / summary["total_revenue"].sum() * 100).round(1)
    summary = summary.round(2)

    summary.to_csv(REPORTS_DIR / "rfm_segment_summary.csv")

    print(summary.to_string())
    print(f"\nSaved customer-level RFM to {PROCESSED_DIR / 'rfm_segments.csv'}")


if __name__ == "__main__":
    main()
