"""
Estimates customer lifetime value using a simple, interpretable formula:

    CLV = Average Order Value x Purchase Frequency (per month) x Expected Lifespan (months)

Expected lifespan is derived from each customer's membership tier, since
higher tiers empirically show longer retention in this dataset. This keeps
the formula transparent and auditable rather than relying on a black-box
survival model.

Usage:
    python src/clv_analysis.py
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Expected customer lifespan assumption (months), by tier.
# Documented assumption: higher-tier members are assumed to remain active
# longer based on typical loyalty-program behavior; can be replaced with a
# survival-analysis estimate if richer tenure data becomes available.
TIER_LIFESPAN_MONTHS = {
    "Basic": 12,
    "Silver": 18,
    "Gold": 27,
    "Platinum": 36,
}


def main():
    feats = pd.read_csv(PROCESSED_DIR / "customer_features.csv")

    feats["expected_lifespan_months"] = feats["membership_tier"].map(TIER_LIFESPAN_MONTHS)
    feats["clv"] = (
        feats["avg_order_value"] * feats["purchase_frequency"] * feats["expected_lifespan_months"]
    ).round(2)

    # tier customers into Platinum/Gold/Silver/Bronze CLV bands using quartiles
    clv_positive = feats.loc[feats["clv"] > 0, "clv"]
    quartiles = clv_positive.quantile([0.25, 0.5, 0.75]).values if len(clv_positive) else [0, 0, 0]

    def clv_band(value):
        if value <= 0:
            return "Bronze"
        if value <= quartiles[0]:
            return "Bronze"
        if value <= quartiles[1]:
            return "Silver"
        if value <= quartiles[2]:
            return "Gold"
        return "Platinum"

    feats["clv_tier"] = feats["clv"].apply(clv_band)

    output_cols = ["customer_id", "membership_tier", "avg_order_value", "purchase_frequency",
                   "expected_lifespan_months", "clv", "clv_tier", "churned"]
    clv_df = feats[output_cols]
    clv_df.to_csv(PROCESSED_DIR / "clv_results.csv", index=False)

    summary = clv_df.groupby("clv_tier").agg(
        customer_count=("customer_id", "count"),
        avg_clv=("clv", "mean"),
        total_clv=("clv", "sum"),
    ).round(2).sort_values("avg_clv", ascending=False)
    summary.to_csv(REPORTS_DIR / "clv_tier_summary.csv")

    print(summary.to_string())
    print(f"\nSaved customer-level CLV to {PROCESSED_DIR / 'clv_results.csv'}")


if __name__ == "__main__":
    main()
