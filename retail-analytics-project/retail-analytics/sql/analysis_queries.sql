-- RetailPulse: Business Analysis SQL Queries
-- Run against retailpulse.db (SQLite)

-- ------------------------------------------------------------
-- Query: Monthly Revenue Trend
-- ------------------------------------------------------------
SELECT
    strftime('%Y-%m', order_date) AS month,
    ROUND(SUM(revenue), 2) AS total_revenue,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(SUM(revenue) * 1.0 / COUNT(DISTINCT order_id), 2) AS avg_order_value
FROM orders
GROUP BY month
ORDER BY month;

-- ------------------------------------------------------------
-- Query: Category Performance
-- ------------------------------------------------------------
SELECT
    p.category,
    ROUND(SUM(o.revenue), 2) AS total_revenue,
    COUNT(DISTINCT o.order_id) AS total_orders,
    ROUND(SUM(o.revenue) * 100.0 / (SELECT SUM(revenue) FROM orders), 2) AS pct_of_total_revenue
FROM orders o
JOIN products p ON o.product_id = p.product_id
GROUP BY p.category
ORDER BY total_revenue DESC;

-- ------------------------------------------------------------
-- Query: Top Customers By Value
-- ------------------------------------------------------------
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

-- ------------------------------------------------------------
-- Query: Repeat Purchase Rate
-- ------------------------------------------------------------
WITH order_counts AS (
    SELECT customer_id, COUNT(DISTINCT order_id) AS n_orders
    FROM orders
    GROUP BY customer_id
)
SELECT
    COUNT(CASE WHEN n_orders > 1 THEN 1 END) * 100.0 / COUNT(*) AS repeat_purchase_rate_pct,
    COUNT(CASE WHEN n_orders = 1 THEN 1 END) * 100.0 / COUNT(*) AS one_time_buyer_pct
FROM order_counts;

-- ------------------------------------------------------------
-- Query: Revenue By Region And Channel
-- ------------------------------------------------------------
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

-- ------------------------------------------------------------
-- Query: Discount Impact On Orders
-- ------------------------------------------------------------
SELECT
    CASE WHEN discount_pct = 0 THEN 'No Discount' ELSE 'Discounted' END AS discount_flag,
    COUNT(*) AS line_items,
    ROUND(AVG(revenue), 2) AS avg_line_revenue,
    ROUND(AVG(quantity), 2) AS avg_quantity
FROM orders
GROUP BY discount_flag;

