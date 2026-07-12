"""
Generates a synthetic but realistic customer-transaction dataset for the
revenue intelligence platform. Run once to populate data/raw/.

Usage:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

RANDOM_SEED = 42
N_CUSTOMERS = 7000
OBSERVATION_START = datetime(2023, 1, 1)
OBSERVATION_END = datetime(2025, 12, 31)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Pune", "Hyderabad", "Chennai",
          "Kolkata", "Ahmedabad", "Jaipur", "Nagpur"]
CHANNELS = ["Organic Search", "Paid Ads", "Referral", "Social Media", "Email", "Direct"]
TIERS = ["Basic", "Silver", "Gold", "Platinum"]
AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
GENDERS = ["Male", "Female", "Other"]

CATEGORIES = {
    "Electronics": (1500, 45000),
    "Fashion": (300, 6000),
    "Home & Kitchen": (250, 12000),
    "Beauty & Personal Care": (150, 3500),
    "Sports & Fitness": (400, 9000),
    "Books & Stationery": (100, 2000),
    "Groceries": (50, 1500),
}
CATEGORY_NAMES = list(CATEGORIES.keys())
CATEGORY_COST_RATIO = {
    "Electronics": 0.78, "Fashion": 0.55, "Home & Kitchen": 0.62,
    "Beauty & Personal Care": 0.5, "Sports & Fitness": 0.6,
    "Books & Stationery": 0.65, "Groceries": 0.82,
}


def random_dates(start, end, size):
    delta_days = (end - start).days
    offsets = rng.integers(0, delta_days + 1, size=size)
    return [start + timedelta(days=int(d)) for d in offsets]


def generate_customers():
    customer_ids = [f"CUST{str(i).zfill(6)}" for i in range(1, N_CUSTOMERS + 1)]
    signup_dates = random_dates(OBSERVATION_START, OBSERVATION_END - timedelta(days=30), N_CUSTOMERS)

    # tier probability skewed toward Basic/Silver, realistic long tail
    tier_probs = [0.45, 0.30, 0.18, 0.07]

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "age_group": rng.choice(AGE_GROUPS, N_CUSTOMERS, p=[0.15, 0.28, 0.24, 0.18, 0.1, 0.05]),
        "gender": rng.choice(GENDERS, N_CUSTOMERS, p=[0.48, 0.48, 0.04]),
        "city": rng.choice(CITIES, N_CUSTOMERS),
        "customer_acquisition_channel": rng.choice(CHANNELS, N_CUSTOMERS,
                                                     p=[0.25, 0.2, 0.15, 0.2, 0.1, 0.1]),
        "membership_tier": rng.choice(TIERS, N_CUSTOMERS, p=tier_probs),
    })
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    return df


def generate_transactions(customers_df):
    """
    Each customer gets a latent 'purchase propensity' and a latent
    'churn tendency' that jointly determine how many transactions they
    generate and how recent their last transaction is. This creates a
    dataset with genuine, learnable churn signal rather than pure noise.
    """
    records = []
    txn_counter = 1

    tier_multiplier = {"Basic": 0.8, "Silver": 1.0, "Gold": 1.4, "Platinum": 2.0}

    for _, cust in customers_df.iterrows():
        propensity = rng.gamma(shape=2.0, scale=1.0) * tier_multiplier[cust["membership_tier"]]
        # churn tendency: higher value -> more likely to go quiet before the window ends
        # skewed toward low values so most customers remain reasonably active
        churn_tendency = rng.beta(1.1, 7.0)

        active_days = (OBSERVATION_END - cust["signup_date"]).days
        if active_days <= 0:
            continue

        expected_orders = max(1, int(propensity * (active_days / 90)))
        expected_orders = min(expected_orders, 120)
        n_orders = max(1, rng.poisson(expected_orders))

        # if customer has high churn tendency, compress purchase dates into
        # the earlier part of their active window (i.e. they go quiet later)
        active_fraction = 1 - churn_tendency * rng.uniform(0.1, 0.6)
        effective_end = cust["signup_date"] + timedelta(days=int(active_days * active_fraction))
        effective_end = min(effective_end, OBSERVATION_END)

        order_dates = random_dates(cust["signup_date"], effective_end, n_orders)

        preferred_categories = rng.choice(CATEGORY_NAMES, size=rng.integers(1, 4), replace=False)

        for od in order_dates:
            category = rng.choice(preferred_categories)
            price_low, price_high = CATEGORIES[category]
            unit_price = round(rng.uniform(price_low, price_high), 2)
            quantity = int(rng.choice([1, 1, 1, 2, 2, 3], p=[0.45, 0.2, 0.15, 0.1, 0.06, 0.04]))
            discount_pct = rng.choice([0, 0, 0.05, 0.1, 0.15, 0.2], p=[0.4, 0.2, 0.15, 0.15, 0.06, 0.04])

            gross = unit_price * quantity
            discount_amt = round(gross * discount_pct, 2)
            revenue = round(gross - discount_amt, 2)
            cost = round(revenue * CATEGORY_COST_RATIO[category] * rng.uniform(0.9, 1.1), 2)
            profit = round(revenue - cost, 2)

            records.append({
                "transaction_id": f"TXN{str(txn_counter).zfill(8)}",
                "customer_id": cust["customer_id"],
                "transaction_date": od,
                "product_id": f"PRD{rng.integers(1000, 9999)}",
                "product_category": category,
                "quantity": quantity,
                "unit_price": unit_price,
                "discount": discount_amt,
                "revenue": revenue,
                "cost": cost,
                "profit": profit,
            })
            txn_counter += 1

    txn_df = pd.DataFrame(records)
    txn_df["transaction_date"] = pd.to_datetime(txn_df["transaction_date"])

    # inject a small amount of realistic data-quality noise for the
    # cleaning module to detect and handle
    n_dupe = int(len(txn_df) * 0.004)
    dupes = txn_df.sample(n=n_dupe, random_state=RANDOM_SEED)
    txn_df = pd.concat([txn_df, dupes], ignore_index=True)

    n_missing = int(len(txn_df) * 0.003)
    missing_idx = rng.choice(txn_df.index, size=n_missing, replace=False)
    txn_df.loc[missing_idx, "discount"] = np.nan

    n_bad = int(len(txn_df) * 0.002)
    bad_idx = rng.choice(txn_df.index, size=n_bad, replace=False)
    txn_df.loc[bad_idx, "quantity"] = -1

    return txn_df.sort_values("transaction_date").reset_index(drop=True)


def main():
    customers_df = generate_customers()
    transactions_df = generate_transactions(customers_df)

    customers_df.to_csv(RAW_DIR / "customers.csv", index=False)
    transactions_df.to_csv(RAW_DIR / "transactions.csv", index=False)

    print(f"Customers generated: {len(customers_df):,}")
    print(f"Transactions generated: {len(transactions_df):,}")
    print(f"Saved to {RAW_DIR}")


if __name__ == "__main__":
    main()
