"""
Acquisition cohort analysis based on each customer's first purchase month.
Produces a monthly retention matrix and a revenue-by-cohort table.

Usage:
    python src/cohort_analysis.py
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
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    txns = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["transaction_date"])

    txns["order_month"] = txns["transaction_date"].dt.to_period("M")
    first_purchase = txns.groupby("customer_id")["order_month"].min().rename("cohort_month")
    txns = txns.merge(first_purchase, on="customer_id")

    txns["cohort_index"] = (
        (txns["order_month"].dt.year - txns["cohort_month"].dt.year) * 12
        + (txns["order_month"].dt.month - txns["cohort_month"].dt.month)
    )

    cohort_data = txns.groupby(["cohort_month", "cohort_index"])["customer_id"].nunique().reset_index()
    cohort_pivot = cohort_data.pivot(index="cohort_month", columns="cohort_index", values="customer_id")

    cohort_size = cohort_pivot.iloc[:, 0]
    retention_matrix = cohort_pivot.divide(cohort_size, axis=0).round(4)

    revenue_by_cohort = txns.groupby(["cohort_month", "cohort_index"])["revenue"].sum().reset_index()
    revenue_pivot = revenue_by_cohort.pivot(index="cohort_month", columns="cohort_index", values="revenue").round(2)

    # keep only first 12 months of retention for a readable heatmap
    max_periods = min(12, retention_matrix.shape[1])
    retention_display = retention_matrix.iloc[:, :max_periods]

    retention_matrix.to_csv(PROCESSED_DIR / "cohort_retention_matrix.csv")
    revenue_pivot.to_csv(PROCESSED_DIR / "cohort_revenue_matrix.csv")

    cohort_summary = pd.DataFrame({
        "cohort_month": cohort_size.index.astype(str),
        "cohort_size": cohort_size.values,
    })
    cohort_summary.to_csv(REPORTS_DIR / "cohort_size_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(retention_display.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(retention_display.shape[1]))
    ax.set_xticklabels(retention_display.columns)
    ax.set_yticks(range(retention_display.shape[0]))
    ax.set_yticklabels([str(m) for m in retention_display.index])
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Acquisition Cohort")
    ax.set_title("Monthly Retention Rate by Acquisition Cohort")
    for i in range(retention_display.shape[0]):
        for j in range(retention_display.shape[1]):
            val = retention_display.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=6.5,
                        color="black" if val < 0.6 else "white")
    fig.colorbar(im, ax=ax, label="Retention Rate")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "cohort_retention_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"Cohorts analyzed: {len(cohort_size)}")
    print(f"Average month-1 retention: {retention_matrix[1].mean():.2%}" if 1 in retention_matrix.columns else "")
    print(f"Saved retention matrix, revenue matrix, and heatmap.")


if __name__ == "__main__":
    main()
