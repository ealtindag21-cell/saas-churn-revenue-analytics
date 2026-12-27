-- ============================================================================
-- European SaaS Customer Churn & Revenue-at-Risk SQL Analysis
-- Database: data/saas_customers.db (SQLite)
-- ============================================================================

-- 1. Executive KPI Overview
-- Measures total customer base, churn rate, total MRR, and annualised churned ARR.
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churned = 0 THEN 1 ELSE 0 END) AS active_customers,
    SUM(churned) AS churned_customers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(monthly_fee_eur), 2) AS total_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_fee_eur ELSE 0 END), 2) AS churned_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_fee_eur * 12 ELSE 0 END), 2) AS churned_arr_eur
FROM saas_customers;

-- 2. European Market Breakdown by Country
SELECT
    country,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_fee_eur), 2) AS avg_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 0 THEN monthly_fee_eur ELSE 0 END), 2) AS active_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_fee_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
FROM saas_customers
GROUP BY country
ORDER BY lost_arr_eur DESC;

-- 3. Plan Tier x Contract Type Matrix (Core Business Driver)
SELECT
    plan_tier,
    contract_type,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(monthly_fee_eur), 2) AS segment_mrr_eur,
    ROUND(SUM(CASE WHEN churned = 1 THEN monthly_fee_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
FROM saas_customers
GROUP BY plan_tier, contract_type
ORDER BY churn_rate_pct DESC;

-- 4. Support Friction & Payment Failure Impact
SELECT
    CASE
        WHEN support_tickets_90d = 0 THEN '0 Tickets'
        WHEN support_tickets_90d BETWEEN 1 AND 2 THEN '1-2 Tickets'
        WHEN support_tickets_90d BETWEEN 3 AND 4 THEN '3-4 Tickets'
        ELSE '5+ Tickets'
    END AS ticket_band,
    CASE
        WHEN payment_failures_12m = 0 THEN 'No Payment Failure'
        ELSE '1+ Payment Failures'
    END AS payment_status,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(nps_score), 2) AS avg_nps
FROM saas_customers
GROUP BY ticket_band, payment_status
ORDER BY churn_rate_pct DESC;

-- 5. Early Warning Watchlist (CTE + Window Function)
-- Ranks top active accounts per country showing strong behavioural churn signals.
WITH at_risk_active AS (
    SELECT
        customer_id,
        country,
        plan_tier,
        contract_type,
        monthly_fee_eur,
        ROUND(monthly_fee_eur * 12, 2) AS annual_value_eur,
        login_change_30d_pct,
        support_tickets_90d,
        payment_failures_12m,
        nps_score,
        RANK() OVER (
            PARTITION BY country
            ORDER BY monthly_fee_eur DESC, support_tickets_90d DESC
        ) AS country_value_rank
    FROM saas_customers
    WHERE churned = 0
      AND (
          login_change_30d_pct <= -25
          OR support_tickets_90d >= 3
          OR payment_failures_12m >= 1
      )
)
SELECT
    customer_id,
    country,
    plan_tier,
    contract_type,
    annual_value_eur,
    login_change_30d_pct,
    support_tickets_90d,
    payment_failures_12m,
    country_value_rank
FROM at_risk_active
WHERE country_value_rank <= 5
ORDER BY country, country_value_rank;

-- 6. Tenure Cohort Retention Analysis
SELECT
    CASE
        WHEN tenure_months <= 3 THEN '01. 1-3 Months (New)'
        WHEN tenure_months <= 6 THEN '02. 4-6 Months'
        WHEN tenure_months <= 12 THEN '03. 7-12 Months'
        WHEN tenure_months <= 24 THEN '04. 13-24 Months'
        ELSE '05. 25+ Months (Mature)'
    END AS tenure_cohort,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_fee_eur), 2) AS avg_mrr_eur
FROM saas_customers
GROUP BY tenure_cohort
ORDER BY tenure_cohort;
