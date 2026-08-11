"""
RetailPulse - EDA, RFM Customer Segmentation & Cohort Retention Analysis

This is the core analytical script. It:
1. Cleans and merges the raw data
2. Builds RFM (Recency, Frequency, Monetary) scores and segments customers
3. Runs a monthly cohort retention analysis
4. Produces all supporting charts for the dashboard/report
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120

DATA_DIR = "/home/claude/retail-analytics/data"
CHART_DIR = "/home/claude/retail-analytics/charts"

# ---------------------------------------------------------------
# LOAD & CLEAN
# ---------------------------------------------------------------
orders = pd.read_csv(f"{DATA_DIR}/orders.csv", parse_dates=["order_date"])
customers = pd.read_csv(f"{DATA_DIR}/customers.csv", parse_dates=["signup_date"])
products = pd.read_csv(f"{DATA_DIR}/products.csv")

# Basic cleaning checks (documented, not just assumed clean)
before = len(orders)
orders = orders.dropna(subset=["customer_id", "order_date", "revenue"])
orders = orders[orders["revenue"] > 0]
after = len(orders)
print(f"Cleaning: removed {before - after} invalid/null rows ({before} -> {after})")

orders_full = orders.merge(products, on="product_id", how="left")

# Order-level table (one row per order, not per line item)
order_level = orders_full.groupby(["order_id", "customer_id", "order_date"]).agg(
    order_revenue=("revenue", "sum"),
    n_items=("product_id", "count")
).reset_index()

# ---------------------------------------------------------------
# 1. MONTHLY REVENUE TREND
# ---------------------------------------------------------------
monthly = orders_full.copy()
monthly["month"] = monthly["order_date"].dt.to_period("M").astype(str)
monthly_rev = monthly.groupby("month")["revenue"].sum().reset_index()

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly_rev["month"], monthly_rev["revenue"] / 1e6, marker="o", linewidth=2, color="#2E5EAA")
ax.fill_between(range(len(monthly_rev)), monthly_rev["revenue"] / 1e6, alpha=0.1, color="#2E5EAA")
ax.set_title("Monthly Revenue Trend (2023–2024)", fontsize=14, fontweight="bold")
ax.set_ylabel("Revenue (₹ Millions)")
ax.set_xlabel("")
plt.xticks(rotation=45, ha="right")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("₹%.1fM"))
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/01_monthly_revenue_trend.png")
plt.close()

# ---------------------------------------------------------------
# 2. CATEGORY PERFORMANCE
# ---------------------------------------------------------------
cat_rev = orders_full.groupby("category")["revenue"].sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
colors = sns.color_palette("Blues_r", len(cat_rev))
ax.barh(cat_rev.index[::-1], (cat_rev.values / 1e6)[::-1], color=colors[::-1])
ax.set_title("Revenue by Product Category", fontsize=14, fontweight="bold")
ax.set_xlabel("Revenue (₹ Millions)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/02_category_performance.png")
plt.close()

# ---------------------------------------------------------------
# 3. RFM SEGMENTATION
# ---------------------------------------------------------------
snapshot_date = order_level["order_date"].max() + pd.Timedelta(days=1)

rfm = order_level.groupby("customer_id").agg(
    recency=("order_date", lambda x: (snapshot_date - x.max()).days),
    frequency=("order_id", "nunique"),
    monetary=("order_revenue", "sum")
).reset_index()

# Score 1-4 (4 = best) using quartiles
rfm["R_score"] = pd.qcut(rfm["recency"], 4, labels=[4, 3, 2, 1]).astype(int)
rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["M_score"] = pd.qcut(rfm["monetary"], 4, labels=[1, 2, 3, 4]).astype(int)
rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]


def segment_customer(row):
    if row["R_score"] >= 3 and row["F_score"] >= 3 and row["M_score"] >= 3:
        return "Champions"
    elif row["R_score"] >= 3 and row["F_score"] >= 2:
        return "Loyal Customers"
    elif row["R_score"] >= 3 and row["F_score"] == 1:
        return "Recent / New Customers"
    elif row["R_score"] == 2 and row["F_score"] >= 2:
        return "At Risk"
    elif row["R_score"] <= 2 and row["M_score"] >= 3:
        return "Cannot Lose Them (High Value, Fading)"
    else:
        return "Lost / Hibernating"


rfm["segment"] = rfm.apply(segment_customer, axis=1)
rfm.to_csv(f"{DATA_DIR}/rfm_segments.csv", index=False)

seg_summary = rfm.groupby("segment").agg(
    customers=("customer_id", "count"),
    avg_monetary=("monetary", "mean"),
    total_monetary=("monetary", "sum")
).sort_values("total_monetary", ascending=False)
seg_summary["pct_of_customers"] = (seg_summary["customers"] / len(rfm) * 100).round(1)
seg_summary["pct_of_revenue"] = (seg_summary["total_monetary"] / seg_summary["total_monetary"].sum() * 100).round(1)
seg_summary.to_csv(f"{DATA_DIR}/rfm_segment_summary.csv")
print("\n=== RFM Segment Summary ===")
print(seg_summary.round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
seg_order = seg_summary.index
colors2 = sns.color_palette("viridis", len(seg_order))
axes[0].barh(seg_order[::-1], seg_summary["pct_of_customers"][::-1], color=colors2[::-1])
axes[0].set_title("% of Customers by Segment", fontweight="bold")
axes[0].set_xlabel("% of Customers")

axes[1].barh(seg_order[::-1], seg_summary["pct_of_revenue"][::-1], color=colors2[::-1])
axes[1].set_title("% of Revenue by Segment", fontweight="bold")
axes[1].set_xlabel("% of Revenue")
plt.suptitle("RFM Customer Segmentation: Customers vs. Revenue Contribution", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/03_rfm_segments.png")
plt.close()

# ---------------------------------------------------------------
# 4. COHORT RETENTION ANALYSIS
# ---------------------------------------------------------------
cust_orders = order_level.merge(customers[["customer_id", "signup_date"]], on="customer_id")
cust_orders["cohort_month"] = cust_orders["signup_date"].dt.to_period("M")
cust_orders["order_month"] = cust_orders["order_date"].dt.to_period("M")
cust_orders["period_number"] = (
    (cust_orders["order_month"] - cust_orders["cohort_month"]).apply(lambda x: x.n)
)

cohort_data = cust_orders.groupby(["cohort_month", "period_number"])["customer_id"].nunique().reset_index()
cohort_pivot = cohort_data.pivot(index="cohort_month", columns="period_number", values="customer_id")

# Cohort size = total customers who SIGNED UP in that month (correct denominator),
# not just the subset who happened to order during their signup month.
customers["cohort_month"] = customers["signup_date"].dt.to_period("M")
cohort_sizes = customers.groupby("cohort_month")["customer_id"].nunique()

retention = cohort_pivot.divide(cohort_sizes, axis=0) * 100
retention = retention.clip(upper=100)  # a customer can't be "more than 100% retained"
retention = retention.iloc[:, :7]  # first 6 months post-signup

retention.to_csv(f"{DATA_DIR}/cohort_retention.csv")

fig, ax = plt.subplots(figsize=(11, 7))
sns.heatmap(retention, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "Retention %"}, ax=ax,
            vmin=0, vmax=100)
ax.set_title("Monthly Cohort Retention (%)", fontsize=14, fontweight="bold")
ax.set_xlabel("Months Since Signup")
ax.set_ylabel("Signup Cohort")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/04_cohort_retention.png")
plt.close()

# ---------------------------------------------------------------
# 5. AOV & DISCOUNT DISTRIBUTION
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.histplot(order_level["order_revenue"], bins=40, color="#2E5EAA", ax=axes[0], kde=True)
axes[0].set_title("Order Value Distribution", fontweight="bold")
axes[0].set_xlabel("Order Revenue (₹)")

region_rev = orders_full.merge(customers[["customer_id", "region"]], on="customer_id")
region_summary = region_rev.groupby("region")["revenue"].sum().sort_values(ascending=False)
axes[1].bar(region_summary.index, region_summary.values / 1e6, color=sns.color_palette("mako", len(region_summary)))
axes[1].set_title("Revenue by Region", fontweight="bold")
axes[1].set_ylabel("Revenue (₹ Millions)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/05_order_value_and_region.png")
plt.close()

print("\nAll EDA charts and RFM/cohort tables saved.")
print(f"Charts saved to: {CHART_DIR}")
