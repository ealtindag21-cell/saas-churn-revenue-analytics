-- =============================================================================
-- European SaaS Business Analytics & Churn Retention SQL Suite
-- Dialect: SQLite (ANSI SQL compatible: CTEs, JOINs, Window Functions)
-- =============================================================================

-- 1. Executive KPI Summary: Total Customers, Active MRR, Churned MRR & ARR Lost
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churned = 0 THEN 1 ELSE 0 END) AS active_customers,
    SUM(churned) AS churned_customers,
    ROUND(100.0 * AVG(churned), 2) AS overall_churn_rate_pct,
    ROUND(SUM(monthly_price_eur), 2) AS total_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur ELSE 0 END), 2) AS lost_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
FROM customers;

-- 2. Churn Rate & Annualized Revenue Loss by Contract Type & Plan Tier
SELECT
    contract_type,
    plan_tier,
    COUNT(*) AS accounts,
    SUM(churned) AS churned_accounts,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
FROM customers
GROUP BY contract_type, plan_tier
ORDER BY churn_rate_pct DESC;

-- 3. Regional Revenue & Churn Share Using Window Functions
WITH country_stats AS (
    SELECT
        country,
        COUNT(*) AS accounts,
        ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
        ROUND(SUM(monthly_price_eur * 12), 2) AS total_arr_eur,
        ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
    FROM customers
    GROUP BY country
)
SELECT
    country,
    accounts,
    churn_rate_pct,
    total_arr_eur,
    lost_arr_eur,
    ROUND(100.0 * lost_arr_eur / SUM(lost_arr_eur) OVER (), 2) AS share_of_total_lost_arr_pct,
    RANK() OVER (ORDER BY lost_arr_eur DESC) AS revenue_loss_rank
FROM country_stats
ORDER BY lost_arr_eur DESC;

-- 4. Behavioral Cohort Analysis: Usage Drop + Support Friction vs. Churn
WITH customer_behavior AS (
    SELECT
        c.customer_id,
        c.plan_tier,
        c.contract_type,
        c.monthly_price_eur,
        c.churned,
        AVG(CASE WHEN u.month_index <= 3 THEN u.active_days END) AS early_avg_days,
        AVG(CASE WHEN u.month_index >= 4 THEN u.active_days END) AS recent_avg_days,
        SUM(u.support_tickets) AS total_tickets,
        SUM(u.payment_failures) AS total_payment_failures
    FROM customers c
    JOIN usage_metrics u ON c.customer_id = u.customer_id
    GROUP BY c.customer_id
)
SELECT
    CASE
        WHEN recent_avg_days < early_avg_days * 0.80 AND total_tickets >= 4 THEN 'High Friction & Declining Usage'
        WHEN recent_avg_days < early_avg_days * 0.80 THEN 'Declining Usage Only'
        WHEN total_tickets >= 4 THEN 'High Support Tickets Only'
        ELSE 'Healthy Engagement'
    END AS engagement_segment,
    COUNT(*) AS accounts,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
FROM customer_behavior
GROUP BY engagement_segment
ORDER BY churn_rate_pct DESC;

-- 5. ML Feature Engineering View (Extracted directly into Python ML Pipeline)
WITH agg_usage AS (
    SELECT
        customer_id,
        AVG(CASE WHEN month_index <= 3 THEN active_days END) AS early_active_days,
        AVG(CASE WHEN month_index >= 4 THEN active_days END) AS recent_active_days,
        AVG(api_calls) AS avg_api_calls,
        AVG(features_used) AS avg_features_used,
        SUM(support_tickets) AS total_support_tickets,
        SUM(payment_failures) AS total_payment_failures
    FROM usage_metrics
    GROUP BY customer_id
)
SELECT
    c.customer_id,
    c.country,
    c.plan_tier,
    c.contract_type,
    c.monthly_price_eur,
    c.tenure_months,
    a.early_active_days,
    a.recent_active_days,
    ROUND((a.early_active_days - a.recent_active_days) / MAX(a.early_active_days, 1.0), 4) AS usage_drop_ratio,
    a.avg_api_calls,
    a.avg_features_used,
    a.total_support_tickets,
    a.total_payment_failures,
    c.churned
FROM customers c
JOIN agg_usage a ON c.customer_id = a.customer_id;
