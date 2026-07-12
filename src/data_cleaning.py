"""
Cleans raw customer and transaction data and writes validated versions to
data/processed/. Assumptions made during cleaning are logged to
outputs/reports/data_quality_summary.txt.

Usage:
    python src/data_cleaning.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def clean_customers(df):
    log = []
    before = len(df)

    df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")
    n_bad_dates = df["signup_date"].isna().sum()
    df = df.dropna(subset=["signup_date"])
    log.append(f"Dropped {n_bad_dates} customer rows with unparseable signup_date")

    dupes = df.duplicated(subset=["customer_id"]).sum()
    df = df.drop_duplicates(subset=["customer_id"], keep="first")
    log.append(f"Removed {dupes} duplicate customer_id rows")

    log.append(f"Customers: {before} -> {len(df)}")
    return df.reset_index(drop=True), log


def clean_transactions(df):
    log = []
    before = len(df)

    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    n_bad_dates = df["transaction_date"].isna().sum()
    df = df.dropna(subset=["transaction_date"])
    log.append(f"Dropped {n_bad_dates} transaction rows with unparseable transaction_date")

    dupes = df.duplicated(subset=["transaction_id"]).sum()
    df = df.drop_duplicates(subset=["transaction_id"], keep="first")
    log.append(f"Removed {dupes} duplicate transaction_id rows")

    n_invalid_qty = (df["quantity"] <= 0).sum()
    df = df[df["quantity"] > 0]
    log.append(f"Removed {n_invalid_qty} rows with non-positive quantity")

    n_missing_discount = df["discount"].isna().sum()
    df["discount"] = df["discount"].fillna(0.0)
    log.append(f"Filled {n_missing_discount} missing discount values with 0.0 "
               f"(assumption: missing discount means no discount applied)")

    n_invalid_revenue = (df["revenue"] <= 0).sum()
    df = df[df["revenue"] > 0]
    log.append(f"Removed {n_invalid_revenue} rows with non-positive revenue")

    n_invalid_profit = (df["cost"] < 0).sum()
    df = df[df["cost"] >= 0]
    log.append(f"Removed {n_invalid_profit} rows with negative cost")

    # outlier treatment: cap revenue at the 99.5th percentile per category
    # rather than dropping, since large orders are plausible but extreme
    # values distort aggregate KPIs
    capped = 0
    for cat, group in df.groupby("product_category"):
        cap_value = group["revenue"].quantile(0.995)
        mask = df["product_category"].eq(cat) & (df["revenue"] > cap_value)
        capped += mask.sum()
        df.loc[mask, "revenue"] = cap_value
    log.append(f"Capped {capped} extreme revenue values at the 99.5th percentile within category")

    df["profit"] = df["revenue"] - df["cost"]

    log.append(f"Transactions: {before} -> {len(df)}")
    return df.reset_index(drop=True), log


def main():
    customers_raw = pd.read_csv(RAW_DIR / "customers.csv")
    transactions_raw = pd.read_csv(RAW_DIR / "transactions.csv")

    customers_clean, cust_log = clean_customers(customers_raw)
    transactions_clean, txn_log = clean_transactions(transactions_raw)

    # keep only transactions belonging to a valid customer
    valid_ids = set(customers_clean["customer_id"])
    before = len(transactions_clean)
    transactions_clean = transactions_clean[transactions_clean["customer_id"].isin(valid_ids)]
    txn_log.append(f"Removed {before - len(transactions_clean)} transactions with unknown customer_id")

    customers_clean.to_csv(PROCESSED_DIR / "customers_clean.csv", index=False)
    transactions_clean.to_csv(PROCESSED_DIR / "transactions_clean.csv", index=False)

    summary_lines = ["DATA QUALITY SUMMARY", "=" * 40, "", "Customers", "-" * 20]
    summary_lines += cust_log
    summary_lines += ["", "Transactions", "-" * 20]
    summary_lines += txn_log
    summary_lines += [
        "",
        "Cleaning assumptions",
        "-" * 20,
        "- Missing discount values treated as 0 (no discount applied).",
        "- Revenue outliers capped at 99.5th percentile per product category "
        "rather than removed, to preserve legitimate large orders.",
        "- Rows with non-positive quantity/revenue or negative cost treated as "
        "data entry errors and removed.",
    ]

    report_path = REPORTS_DIR / "data_quality_summary.txt"
    report_path.write_text("\n".join(summary_lines))

    print("\n".join(summary_lines))
    print(f"\nCleaned data saved to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
