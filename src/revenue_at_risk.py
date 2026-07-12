"""
Revenue-at-Risk Engine.

Combines predicted churn probability with expected future revenue to
quantify how much revenue is genuinely at risk, and produces a ranked
retention action list.

    Revenue at Risk = Churn Probability x Expected Future Revenue

Expected future revenue is derived from CLV (see clv_analysis.py), since
CLV already encodes historical spending velocity and an assumed remaining
lifespan. This keeps the formula transparent and traceable to a single
documented source rather than introducing a second, competing estimate.

Retention Priority Score = 0.4 x churn_probability (normalized)
                          + 0.35 x revenue_at_risk (normalized)
                          + 0.15 x CLV (normalized)
                          + 0.10 x RFM segment weight

Usage:
    python src/revenue_at_risk.py
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

# Segment weight reflects strategic importance of retaining a segment,
# on top of pure financial risk (e.g. Cannot Lose Them customers warrant
# extra attention even when the raw numbers are similar to another segment).
SEGMENT_WEIGHT = {
    "Champions": 0.9, "Cannot Lose Them": 1.0, "Loyal Customers": 0.85,
    "At Risk": 0.8, "Potential Loyalists": 0.6, "New Customers": 0.5,
    "Hibernating": 0.3, "Lost": 0.1,
}


def minmax(series):
    lo, hi = series.min(), series.max()
    if hi == lo:
        return series * 0
    return (series - lo) / (hi - lo)


def main():
    churn = pd.read_csv(PREDICTIONS_DIR / "churn_predictions.csv")
    clv = pd.read_csv(PROCESSED_DIR / "clv_results.csv")
    rfm = pd.read_csv(PROCESSED_DIR / "rfm_segments.csv")
    features = pd.read_csv(PROCESSED_DIR / "customer_features.csv")

    df = churn.merge(clv, on="customer_id", how="left")
    df = df.merge(rfm[["customer_id", "segment", "recency", "frequency", "monetary"]], on="customer_id", how="left")
    df = df.merge(features[["customer_id", "membership_tier", "total_revenue"]], on="customer_id",
                  how="left", suffixes=("", "_dup"))

    # expected future revenue: CLV represents total remaining expected value;
    # convert to an annualized figure so "at risk" reflects roughly the next
    # 12 months rather than the full multi-year lifespan
    df["expected_future_revenue_12m"] = (df["clv"] / df["expected_lifespan_months"] * 12).round(2)
    df["revenue_at_risk"] = (df["churn_probability"] * df["expected_future_revenue_12m"]).round(2)

    df["segment_weight"] = df["segment"].map(SEGMENT_WEIGHT).fillna(0.4)
    df["retention_priority_score"] = (
        0.40 * minmax(df["churn_probability"])
        + 0.35 * minmax(df["revenue_at_risk"])
        + 0.15 * minmax(df["clv"])
        + 0.10 * df["segment_weight"]
    ).round(4)

    df = df.sort_values("retention_priority_score", ascending=False)

    output_cols = [
        "customer_id", "membership_tier", "segment", "clv_tier", "clv",
        "expected_future_revenue_12m", "churn_probability", "risk_category",
        "revenue_at_risk", "retention_priority_score",
    ]
    df[output_cols].to_csv(PREDICTIONS_DIR / "revenue_at_risk.csv", index=False)

    top_200 = df[output_cols].head(200)
    top_200.to_csv(PREDICTIONS_DIR / "retention_action_list_top200.csv", index=False)

    total_at_risk = df["revenue_at_risk"].sum()
    high_value_at_risk = df[
        (df["risk_category"].isin(["High Risk", "Critical Risk"])) & (df["clv_tier"].isin(["Gold", "Platinum"]))
    ]
    n_high_value_at_risk = len(high_value_at_risk)
    high_value_at_risk_amount = high_value_at_risk["revenue_at_risk"].sum()

    by_segment = df.groupby("segment")["revenue_at_risk"].sum().sort_values(ascending=False).round(2)
    by_risk_cat = df.groupby("risk_category")["revenue_at_risk"].sum().sort_values(ascending=False).round(2)
    by_tier = df.groupby("membership_tier")["revenue_at_risk"].sum().sort_values(ascending=False).round(2)

    by_segment.to_csv(REPORTS_DIR / "revenue_at_risk_by_segment.csv")
    by_risk_cat.to_csv(REPORTS_DIR / "revenue_at_risk_by_risk_category.csv")
    by_tier.to_csv(REPORTS_DIR / "revenue_at_risk_by_tier.csv")

    statement = (
        f"Rs {total_at_risk:,.0f} in projected 12-month revenue is currently at risk across "
        f"{n_high_value_at_risk:,} high-value customers (Gold/Platinum CLV tier) with high or "
        f"critical churn probability, totaling Rs {high_value_at_risk_amount:,.0f} of that risk."
    )
    (REPORTS_DIR / "revenue_at_risk_statement.txt").write_text(statement)

    print(statement)
    print(f"\nTotal revenue at risk: Rs {total_at_risk:,.0f}")
    print("\nBy segment:\n", by_segment.to_string())
    print("\nBy risk category:\n", by_risk_cat.to_string())
    print(f"\nSaved ranked retention list -> {PREDICTIONS_DIR / 'retention_action_list_top200.csv'}")


if __name__ == "__main__":
    main()
