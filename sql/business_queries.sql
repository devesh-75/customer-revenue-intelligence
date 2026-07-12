-- Customer Revenue Intelligence & Churn Analytics Platform
-- Business analysis queries (PostgreSQL syntax)

-- 1. Top 20 customers by lifetime revenue
SELECT
    c.customer_id,
    c.membership_tier,
    c.city,
    SUM(t.revenue) AS lifetime_revenue,
    COUNT(t.transaction_id) AS total_orders
FROM customers c
JOIN transactions t ON t.customer_id = c.customer_id
GROUP BY c.customer_id, c.membership_tier, c.city
ORDER BY lifetime_revenue DESC
LIMIT 20;


-- 2. Monthly revenue growth (month-over-month %) using LAG()
WITH monthly_revenue AS (
    SELECT
        DATE_TRUNC('month', transaction_date) AS revenue_month,
        SUM(revenue) AS total_revenue
    FROM transactions
    GROUP BY DATE_TRUNC('month', transaction_date)
)
SELECT
    revenue_month,
    total_revenue,
    LAG(total_revenue) OVER (ORDER BY revenue_month) AS prev_month_revenue,
    ROUND(
        100.0 * (total_revenue - LAG(total_revenue) OVER (ORDER BY revenue_month))
        / NULLIF(LAG(total_revenue) OVER (ORDER BY revenue_month), 0), 2
    ) AS mom_growth_pct
FROM monthly_revenue
ORDER BY revenue_month;


-- 3. Product category profitability (margin %)
SELECT
    product_category,
    SUM(revenue) AS total_revenue,
    SUM(profit) AS total_profit,
    ROUND(100.0 * SUM(profit) / NULLIF(SUM(revenue), 0), 2) AS profit_margin_pct
FROM transactions
GROUP BY product_category
ORDER BY total_profit DESC;


-- 4. Customer ranking by lifetime revenue within each city
SELECT
    c.customer_id,
    c.city,
    SUM(t.revenue) AS lifetime_revenue,
    RANK() OVER (PARTITION BY c.city ORDER BY SUM(t.revenue) DESC) AS city_rank
FROM customers c
JOIN transactions t ON t.customer_id = c.customer_id
GROUP BY c.customer_id, c.city;


-- 5. Repeat purchase rate (customers with 2+ orders / all customers with an order)
SELECT
    COUNT(*) FILTER (WHERE order_count >= 2) AS repeat_customers,
    COUNT(*) AS customers_with_orders,
    ROUND(100.0 * COUNT(*) FILTER (WHERE order_count >= 2) / NULLIF(COUNT(*), 0), 2) AS repeat_purchase_rate_pct
FROM (
    SELECT customer_id, COUNT(*) AS order_count
    FROM transactions
    GROUP BY customer_id
) customer_orders;


-- 6. Customers showing declining purchase behavior (last 90 days vs prior 90 days)
WITH recent AS (
    SELECT customer_id, SUM(revenue) AS recent_revenue
    FROM transactions
    WHERE transaction_date > (SELECT MAX(transaction_date) - INTERVAL '90 days' FROM transactions)
    GROUP BY customer_id
),
prior AS (
    SELECT customer_id, SUM(revenue) AS prior_revenue
    FROM transactions
    WHERE transaction_date BETWEEN
        (SELECT MAX(transaction_date) - INTERVAL '180 days' FROM transactions)
        AND (SELECT MAX(transaction_date) - INTERVAL '90 days' FROM transactions)
    GROUP BY customer_id
)
SELECT
    p.customer_id,
    p.prior_revenue,
    COALESCE(r.recent_revenue, 0) AS recent_revenue,
    ROUND(100.0 * (COALESCE(r.recent_revenue, 0) - p.prior_revenue) / NULLIF(p.prior_revenue, 0), 2) AS pct_change
FROM prior p
LEFT JOIN recent r ON r.customer_id = p.customer_id
WHERE COALESCE(r.recent_revenue, 0) < p.prior_revenue
ORDER BY pct_change ASC
LIMIT 50;


-- 7. Revenue contribution by membership tier
SELECT
    c.membership_tier,
    SUM(t.revenue) AS total_revenue,
    ROUND(100.0 * SUM(t.revenue) / SUM(SUM(t.revenue)) OVER (), 2) AS revenue_share_pct
FROM customers c
JOIN transactions t ON t.customer_id = c.customer_id
GROUP BY c.membership_tier
ORDER BY total_revenue DESC;


-- 8. Customer percentile ranking by lifetime revenue
SELECT
    customer_id,
    lifetime_revenue,
    ROUND(100 * PERCENT_RANK() OVER (ORDER BY lifetime_revenue), 2) AS revenue_percentile
FROM (
    SELECT customer_id, SUM(revenue) AS lifetime_revenue
    FROM transactions
    GROUP BY customer_id
) customer_revenue
ORDER BY lifetime_revenue DESC;


-- 9. High-value customers who have gone inactive (no purchase in the last 90 days)
WITH customer_stats AS (
    SELECT
        customer_id,
        SUM(revenue) AS lifetime_revenue,
        MAX(transaction_date) AS last_purchase_date
    FROM transactions
    GROUP BY customer_id
)
SELECT
    cs.customer_id,
    cs.lifetime_revenue,
    cs.last_purchase_date,
    (SELECT MAX(transaction_date) FROM transactions) - cs.last_purchase_date AS days_inactive
FROM customer_stats cs
WHERE cs.lifetime_revenue > (SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY lifetime_revenue) FROM customer_stats)
  AND cs.last_purchase_date < (SELECT MAX(transaction_date) - INTERVAL '90 days' FROM transactions)
ORDER BY cs.lifetime_revenue DESC;


-- 10. Average order value and order frequency segmented by acquisition channel
SELECT
    c.customer_acquisition_channel,
    COUNT(DISTINCT c.customer_id) AS customers,
    ROUND(AVG(t.revenue), 2) AS avg_order_value,
    ROUND(COUNT(t.transaction_id)::NUMERIC / NULLIF(COUNT(DISTINCT c.customer_id), 0), 2) AS avg_orders_per_customer
FROM customers c
JOIN transactions t ON t.customer_id = c.customer_id
GROUP BY c.customer_acquisition_channel
ORDER BY avg_order_value DESC;


-- 11. Cohort-style new vs returning customer revenue split, by month
SELECT
    revenue_month,
    SUM(CASE WHEN is_first_month THEN revenue ELSE 0 END) AS new_customer_revenue,
    SUM(CASE WHEN NOT is_first_month THEN revenue ELSE 0 END) AS returning_customer_revenue
FROM (
    SELECT
        t.customer_id,
        t.revenue,
        DATE_TRUNC('month', t.transaction_date) AS revenue_month,
        DATE_TRUNC('month', t.transaction_date) = DATE_TRUNC('month', MIN(t.transaction_date) OVER (PARTITION BY t.customer_id)) AS is_first_month
    FROM transactions t
) monthly_flagged
GROUP BY revenue_month
ORDER BY revenue_month;


-- 12. Category-level repeat purchase behavior (CASE-based classification)
SELECT
    product_category,
    COUNT(*) AS total_orders,
    SUM(CASE WHEN quantity > 1 THEN 1 ELSE 0 END) AS multi_unit_orders,
    ROUND(100.0 * SUM(CASE WHEN quantity > 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS multi_unit_order_pct
FROM transactions
GROUP BY product_category
ORDER BY multi_unit_order_pct DESC;
