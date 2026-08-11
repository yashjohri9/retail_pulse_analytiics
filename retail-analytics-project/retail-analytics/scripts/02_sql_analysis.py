"""
RetailPulse - SQL Analysis Layer
Loads the generated CSVs into a SQLite database and runs a set of
business-critical SQL queries: revenue trends, category performance,
customer value, and repeat purchase behavior.

Queries are also saved standalone in sql/analysis_queries.sql so they
can be shown on their own (e.g. in a GitHub README or SQL portfolio
section) without needing to run the Python wrapper.
"""

import sqlite3
import pandas as pd

DATA_DIR = "/home/claude/retail-analytics/data"
DB_PATH = "/home/claude/retail-analytics/retailpulse.db"

conn = sqlite3.connect(DB_PATH)

customers = pd.read_csv(f"{DATA_DIR}/customers.csv", parse_dates=["signup_date"])
products = pd.read_csv(f"{DATA_DIR}/products.csv")
orders = pd.read_csv(f"{DATA_DIR}/orders.csv", parse_dates=["order_date"])

customers.to_sql("customers", conn, if_exists="replace", index=False)
products.to_sql("products", conn, if_exists="replace", index=False)
orders.to_sql("orders", conn, if_exists="replace", index=False)

queries = {}

queries["monthly_revenue_trend"] = """
SELECT
    strftime('%Y-%m', order_date) AS month,
    ROUND(SUM(revenue), 2) AS total_revenue,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(SUM(revenue) * 1.0 / COUNT(DISTINCT order_id), 2) AS avg_order_value
FROM orders
GROUP BY month
ORDER BY month;
"""

queries["category_performance"] = """
SELECT
    p.category,
    ROUND(SUM(o.revenue), 2) AS total_revenue,
    COUNT(DISTINCT o.order_id) AS total_orders,
    ROUND(SUM(o.revenue) * 100.0 / (SELECT SUM(revenue) FROM orders), 2) AS pct_of_total_revenue
FROM orders o
JOIN products p ON o.product_id = p.product_id
GROUP BY p.category
ORDER BY total_revenue DESC;
"""

queries["top_customers_by_value"] = """
SELECT
    o.customer_id,
    c.region,
    c.acquisition_channel,
    COUNT(DISTINCT o.order_id) AS total_orders,
    ROUND(SUM(o.revenue), 2) AS lifetime_value
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
GROUP BY o.customer_id
ORDER BY lifetime_value DESC
LIMIT 20;
"""

queries["repeat_purchase_rate"] = """
WITH order_counts AS (
    SELECT customer_id, COUNT(DISTINCT order_id) AS n_orders
    FROM orders
    GROUP BY customer_id
)
SELECT
    COUNT(CASE WHEN n_orders > 1 THEN 1 END) * 100.0 / COUNT(*) AS repeat_purchase_rate_pct,
    COUNT(CASE WHEN n_orders = 1 THEN 1 END) * 100.0 / COUNT(*) AS one_time_buyer_pct
FROM order_counts;
"""

queries["revenue_by_region_and_channel"] = """
SELECT
    c.region,
    c.acquisition_channel,
    ROUND(SUM(o.revenue), 2) AS total_revenue,
    COUNT(DISTINCT o.customer_id) AS unique_customers,
    ROUND(SUM(o.revenue) * 1.0 / COUNT(DISTINCT o.customer_id), 2) AS revenue_per_customer
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
GROUP BY c.region, c.acquisition_channel
ORDER BY total_revenue DESC;
"""

queries["discount_impact_on_orders"] = """
SELECT
    CASE WHEN discount_pct = 0 THEN 'No Discount' ELSE 'Discounted' END AS discount_flag,
    COUNT(*) AS line_items,
    ROUND(AVG(revenue), 2) AS avg_line_revenue,
    ROUND(AVG(quantity), 2) AS avg_quantity
FROM orders
GROUP BY discount_flag;
"""

results = {}
for name, sql in queries.items():
    df = pd.read_sql_query(sql, conn)
    results[name] = df
    df.to_csv(f"/home/claude/retail-analytics/data/query_{name}.csv", index=False)
    print(f"\n=== {name} ===")
    print(df.head(10).to_string(index=False))

# Save all raw queries to a standalone .sql file for portfolio display
with open("/home/claude/retail-analytics/sql/analysis_queries.sql", "w") as f:
    f.write("-- RetailPulse: Business Analysis SQL Queries\n")
    f.write("-- Run against retailpulse.db (SQLite)\n\n")
    for name, sql in queries.items():
        f.write(f"-- {'-' * 60}\n-- Query: {name.replace('_', ' ').title()}\n-- {'-' * 60}\n")
        f.write(sql.strip() + "\n\n")

conn.close()
print("\nAll queries executed and saved. Database: retailpulse.db")
