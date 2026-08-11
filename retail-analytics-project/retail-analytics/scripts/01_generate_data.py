"""
RetailPulse - Synthetic Data Generator
Generates a realistic e-commerce transactional dataset:
customers.csv, products.csv, orders.csv

The data simulates 2 years of an online retail marketplace with
seasonality, repeat customers, churn patterns, and category mix -
built specifically so downstream analysis (RFM, cohort retention,
churn modeling) has genuine signal to find, not just noise.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

# ---------------------------------------------------------------
# 1. PRODUCTS
# ---------------------------------------------------------------
categories = {
    "Electronics": (1500, 45000),
    "Fashion": (299, 4999),
    "Home & Kitchen": (399, 12000),
    "Beauty & Personal Care": (149, 2999),
    "Sports & Fitness": (299, 8999),
    "Books": (99, 1499),
    "Grocery": (49, 999),
}

n_products = 220
product_ids = [f"P{str(i).zfill(4)}" for i in range(1, n_products + 1)]
product_cat = np.random.choice(list(categories.keys()), size=n_products,
                                p=[0.18, 0.24, 0.16, 0.14, 0.10, 0.08, 0.10])
product_price = []
for cat in product_cat:
    lo, hi = categories[cat]
    product_price.append(round(np.random.uniform(lo, hi), 2))

products = pd.DataFrame({
    "product_id": product_ids,
    "category": product_cat,
    "price": product_price,
})
products.to_csv("/home/claude/retail-analytics/data/products.csv", index=False)

# ---------------------------------------------------------------
# 2. CUSTOMERS
# ---------------------------------------------------------------
n_customers = 3000
regions = ["North", "South", "East", "West", "Central"]
signup_start = datetime(2023, 1, 1)
signup_end = datetime(2024, 9, 30)
signup_days = (signup_end - signup_start).days

signup_dates = [signup_start + timedelta(days=int(np.random.uniform(0, signup_days)))
                for _ in range(n_customers)]

# Assign each customer a "persona" that drives future behavior
# loyal: frequent repeat buyer | occasional: sporadic | one_time: rarely returns
persona = np.random.choice(
    ["loyal", "occasional", "one_time"],
    size=n_customers,
    p=[0.18, 0.42, 0.40]
)

customers = pd.DataFrame({
    "customer_id": [f"C{str(i).zfill(5)}" for i in range(1, n_customers + 1)],
    "signup_date": signup_dates,
    "region": np.random.choice(regions, size=n_customers, p=[0.22, 0.20, 0.18, 0.25, 0.15]),
    "acquisition_channel": np.random.choice(
        ["Organic Search", "Paid Ads", "Social Media", "Referral", "Email"],
        size=n_customers, p=[0.30, 0.28, 0.20, 0.12, 0.10]
    ),
    "persona": persona,  # kept for validation only; dropped before analysis
})
customers.to_csv("/home/claude/retail-analytics/data/customers.csv", index=False)

# ---------------------------------------------------------------
# 3. ORDERS (transactional line-level data)
# ---------------------------------------------------------------
analysis_end = datetime(2024, 12, 31)

order_rows = []
order_counter = 1

persona_order_lambda = {"loyal": 14, "occasional": 4, "one_time": 1.15}
persona_churn_month = {"loyal": None, "occasional": 9, "one_time": 2}  # months of activity window

for _, cust in customers.iterrows():
    lam = persona_order_lambda[cust["persona"]]
    n_orders = max(1, np.random.poisson(lam)) if cust["persona"] != "one_time" else (
        1 if np.random.rand() < 0.82 else 2
    )

    active_days = (analysis_end - cust["signup_date"]).days
    if active_days <= 0:
        continue

    # Active window shrinks for churn-prone personas
    window_cap = persona_churn_month[cust["persona"]]
    if window_cap is not None:
        active_days = min(active_days, window_cap * 30 + np.random.randint(0, 30))

    for _ in range(n_orders):
        offset = np.random.uniform(0, max(active_days, 1))
        order_date = cust["signup_date"] + timedelta(days=offset)
        if order_date > analysis_end:
            continue

        # Seasonality boost: Oct-Dec (festive/holiday season)
        month = order_date.month
        seasonal_multiplier = 1.6 if month in (10, 11, 12) else (0.85 if month in (6, 7) else 1.0)
        if np.random.rand() > min(seasonal_multiplier / 1.6, 1.0) and month in (6, 7):
            continue  # slight dampening in off-season

        n_items = np.random.choice([1, 2, 3, 4], p=[0.45, 0.30, 0.16, 0.09])
        chosen_products = np.random.choice(product_ids, size=n_items, replace=False)

        for pid in chosen_products:
            price = products.loc[products.product_id == pid, "price"].values[0]
            qty = np.random.choice([1, 1, 1, 2, 3], p=[0.55, 0.15, 0.15, 0.10, 0.05])
            discount_pct = np.random.choice([0, 0, 0, 5, 10, 15, 20], p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05])
            revenue = round(price * qty * (1 - discount_pct / 100), 2)

            order_rows.append({
                "order_id": f"O{str(order_counter).zfill(6)}",
                "customer_id": cust["customer_id"],
                "product_id": pid,
                "order_date": order_date.date().isoformat(),
                "quantity": qty,
                "discount_pct": discount_pct,
                "revenue": revenue,
            })
        order_counter += 1

orders = pd.DataFrame(order_rows)
orders.to_csv("/home/claude/retail-analytics/data/orders.csv", index=False)

# Drop persona from the customer file before it's used downstream —
# it was only a generation device to create realistic behavioral signal;
# a real dataset wouldn't hand you the churn label like this.
customers_clean = customers.drop(columns=["persona"])
customers_clean.to_csv("/home/claude/retail-analytics/data/customers.csv", index=False)
# Keep the persona mapping separately for optional model validation only.
customers[["customer_id", "persona"]].to_csv(
    "/home/claude/retail-analytics/data/_persona_reference.csv", index=False
)

print(f"Generated {len(customers)} customers, {len(products)} products, "
      f"{len(orders)} order line items across {orders['order_id'].nunique()} orders.")
print(f"Total revenue: ₹{orders['revenue'].sum():,.0f}")
print(f"Date range: {orders['order_date'].min()} to {orders['order_date'].max()}")
