-- ================================================================
-- DECODING CUSTOMER VALUE: SQL SEGMENTATION QUERIES
-- Consulting & Analytics Club, IIT Guwahati | Summer Projects '26
-- ================================================================

-- ==============================================================
-- Q1 Loyal vs Promo Buyers
-- ==============================================================
SELECT
    CASE
        WHEN promo_dependency_score < 0.20 AND recency_score >= 0.60
            THEN 'Genuinely Loyal'
        WHEN promo_dependency_score >= 0.70
            THEN 'Discount-Only Buyer'
        WHEN promo_dependency_score BETWEEN 0.20 AND 0.69 AND recency_score >= 0.40
            THEN 'Moderate Buyer'
        ELSE 'At-Risk / Disengaged'
    END AS loyalty_profile,
    COUNT(*)                                           AS members,
    ROUND(AVG(total_revenue_net), 2)                   AS avg_net_revenue,
    ROUND(AVG(total_purchases), 1)                     AS avg_purchases,
    ROUND(AVG(promo_dependency_score) * 100, 1)        AS avg_promo_dep_pct,
    ROUND(AVG(satisfaction_score), 2)                  AS avg_satisfaction,
    ROUND(AVG(total_discount_given), 2)                AS avg_discount_spent,
    ROUND(AVG(revenue_quality_index) * 100, 1)         AS avg_margin_kept_pct
FROM customers
GROUP BY loyalty_profile
ORDER BY avg_net_revenue DESC;

-- ==============================================================
-- Q2 CLV Predictors
-- ==============================================================
WITH clv_tiers AS (
    SELECT *,
        CASE
            WHEN clv_proxy >= (SELECT AVG(clv_proxy) + 0.5*ABS(AVG(clv_proxy)) FROM customers)
                THEN 'High CLV'
            WHEN clv_proxy >= (SELECT AVG(clv_proxy) FROM customers)
                THEN 'Mid CLV'
            ELSE 'Low CLV'
        END AS clv_tier
    FROM customers
)
SELECT
    clv_tier,
    COUNT(*)                                                AS members,
    ROUND(AVG(total_purchases), 1)                          AS avg_purchases,
    ROUND(AVG(purchase_frequency_monthly), 3)               AS avg_monthly_freq,
    ROUND(AVG(promo_dependency_score) * 100, 1)             AS avg_promo_dep_pct,
    ROUND(AVG(category_breadth_score) * 4, 2)               AS avg_categories,
    ROUND(AVG(satisfaction_score), 2)                       AS avg_satisfaction,
    ROUND(AVG(return_rate) * 100, 1)                        AS avg_return_pct,
    ROUND(AVG(member_tenure_days), 0)                       AS avg_tenure_days,
    ROUND(AVG(revenue_quality_index) * 100, 1)              AS avg_margin_pct
FROM clv_tiers
GROUP BY clv_tier
ORDER BY avg_purchases DESC;

-- ==============================================================
-- Q3 Geo Demographic Opportunity
-- ==============================================================
SELECT
    state,
    COUNT(*)                                            AS total_customers,
    ROUND(AVG(total_revenue_net), 2)                    AS avg_net_revenue,
    ROUND(SUM(total_revenue_net), 2)                    AS total_net_revenue,
    ROUND(AVG(promo_dependency_score) * 100, 1)         AS avg_promo_dep_pct,
    ROUND(AVG(purchase_frequency_monthly), 3)           AS avg_monthly_freq,
    ROUND(AVG(satisfaction_score), 2)                   AS avg_satisfaction,
    ROUND(SUM(CASE WHEN is_loyal=1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1)
                                                        AS loyal_customer_pct,
    CASE
        WHEN AVG(promo_dependency_score) < 0.30
             AND AVG(total_revenue_net) > (SELECT AVG(total_revenue_net) FROM customers)
            THEN 'HIGH OPPORTUNITY — Organic Demand'
        WHEN AVG(promo_dependency_score) >= 0.60
            THEN 'Discount-Driven — Margin Risk'
        ELSE 'Moderate Opportunity'
    END AS market_quality
FROM customers
GROUP BY state
HAVING total_customers >= 30
ORDER BY avg_net_revenue DESC
LIMIT 15;

-- ==============================================================
-- Q4 Promo Strategy Restructure
-- ==============================================================
WITH promo_segments AS (
    SELECT *,
        CASE
            WHEN promo_dependency_score < 0.20 THEN 'Promo-Independent'
            WHEN promo_dependency_score BETWEEN 0.20 AND 0.49 THEN 'Occasional Promo User'
            WHEN promo_dependency_score BETWEEN 0.50 AND 0.74 THEN 'Frequent Promo User'
            ELSE 'Promo-Dependent'
        END AS promo_segment
    FROM customers
)
SELECT
    promo_segment,
    COUNT(*)                                            AS customers,
    ROUND(AVG(total_revenue_gross), 2)                  AS avg_gross_revenue,
    ROUND(AVG(total_discount_given), 2)                 AS avg_discount_cost,
    ROUND(AVG(total_revenue_net), 2)                    AS avg_net_revenue,
    ROUND(AVG(total_discount_given) * COUNT(*), 2)      AS total_discount_spend,
    ROUND(AVG(revenue_quality_index) * 100, 1)          AS margin_retained_pct,
    ROUND(AVG(total_purchases), 1)                      AS avg_purchases,
    ROUND(AVG(recency_score) * 100, 1)                  AS avg_recency_score,
    ROUND(AVG(satisfaction_score), 2)                   AS avg_satisfaction
FROM promo_segments
GROUP BY promo_segment
ORDER BY avg_net_revenue DESC;

-- ==============================================================
-- Q5 Ideal Customer Profile
-- ==============================================================
WITH top_customers AS (
    SELECT *,
        NTILE(10) OVER (ORDER BY clv_proxy DESC) AS clv_decile
    FROM customers
),
icp AS (
    SELECT *
    FROM top_customers
    WHERE clv_decile = 1  -- top 10% by CLV
)
SELECT
    'TOP 10%% CLV'                                       AS profile_group,
    COUNT(*)                                             AS count,
    ROUND(AVG(age), 1)                                   AS avg_age,
    ROUND(AVG(total_revenue_net), 2)                     AS avg_net_revenue,
    ROUND(AVG(total_purchases), 1)                       AS avg_purchases,
    ROUND(AVG(promo_dependency_score) * 100, 1)          AS avg_promo_dep_pct,
    ROUND(AVG(category_breadth_score) * 4, 2)            AS avg_categories_bought,
    ROUND(AVG(satisfaction_score), 2)                    AS avg_satisfaction,
    ROUND(AVG(member_tenure_days), 0)                    AS avg_tenure_days,
    ROUND(AVG(revenue_quality_index) * 100, 1)           AS avg_margin_pct,
    ROUND(AVG(return_rate) * 100, 1)                     AS avg_return_pct,
    (SELECT payment_method FROM customers
     GROUP BY payment_method ORDER BY COUNT(*) DESC LIMIT 1)  AS top_payment_method,
    (SELECT primary_category FROM icp
     GROUP BY primary_category ORDER BY COUNT(*) DESC LIMIT 1) AS top_category
FROM icp

UNION ALL

SELECT
    'BOTTOM 50%% CLV',
    COUNT(*),
    ROUND(AVG(age), 1),
    ROUND(AVG(total_revenue_net), 2),
    ROUND(AVG(total_purchases), 1),
    ROUND(AVG(promo_dependency_score) * 100, 1),
    ROUND(AVG(category_breadth_score) * 4, 2),
    ROUND(AVG(satisfaction_score), 2),
    ROUND(AVG(member_tenure_days), 0),
    ROUND(AVG(revenue_quality_index) * 100, 1),
    ROUND(AVG(return_rate) * 100, 1),
    (SELECT payment_method FROM customers
     GROUP BY payment_method ORDER BY COUNT(*) DESC LIMIT 1),
    (SELECT primary_category FROM customers WHERE clv_proxy <=
        (SELECT PERCENTILE_50 FROM (
            SELECT AVG(clv_proxy) AS PERCENTILE_50 FROM customers
        ))
     GROUP BY primary_category ORDER BY COUNT(*) DESC LIMIT 1)
FROM customers
WHERE clv_proxy <= (SELECT AVG(clv_proxy) FROM customers);

