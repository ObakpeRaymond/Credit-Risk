-- =============================================================================
-- Aggregate SQL queries used to build Chapter 4 EDA tables (§3.4).
-- Each named block produces one results frame consumed by the orchestrator.
-- =============================================================================

-- :name default_rate_overall
SELECT
    COUNT(*)                                AS n_clients,
    SUM(DEFAULT_FLAG)                       AS n_defaults,
    ROUND(AVG(DEFAULT_FLAG) * 100.0, 2)     AS default_rate_pct
FROM target;

-- :name default_rate_by_sex
SELECT
    d.SEX,
    CASE d.SEX WHEN 1 THEN 'Male' WHEN 2 THEN 'Female' ELSE 'Unknown' END AS sex_label,
    COUNT(*)                                AS n_clients,
    SUM(t.DEFAULT_FLAG)                     AS n_defaults,
    ROUND(AVG(t.DEFAULT_FLAG) * 100.0, 2)   AS default_rate_pct
FROM client_demographics d
JOIN target t USING (CLIENT_ID)
GROUP BY d.SEX
ORDER BY d.SEX;

-- :name default_rate_by_education
SELECT
    d.EDUCATION,
    CASE d.EDUCATION
         WHEN 1 THEN 'Graduate School'
         WHEN 2 THEN 'University'
         WHEN 3 THEN 'High School'
         WHEN 4 THEN 'Others'
         ELSE 'Unknown' END                 AS education_label,
    COUNT(*)                                AS n_clients,
    SUM(t.DEFAULT_FLAG)                     AS n_defaults,
    ROUND(AVG(t.DEFAULT_FLAG) * 100.0, 2)   AS default_rate_pct
FROM client_demographics d
JOIN target t USING (CLIENT_ID)
GROUP BY d.EDUCATION
ORDER BY d.EDUCATION;

-- :name default_rate_by_marriage
SELECT
    d.MARRIAGE,
    CASE d.MARRIAGE
         WHEN 1 THEN 'Married'
         WHEN 2 THEN 'Single'
         WHEN 3 THEN 'Others'
         ELSE 'Unknown' END                 AS marriage_label,
    COUNT(*)                                AS n_clients,
    SUM(t.DEFAULT_FLAG)                     AS n_defaults,
    ROUND(AVG(t.DEFAULT_FLAG) * 100.0, 2)   AS default_rate_pct
FROM client_demographics d
JOIN target t USING (CLIENT_ID)
GROUP BY d.MARRIAGE
ORDER BY d.MARRIAGE;

-- :name default_rate_by_age_band
SELECT
    CASE
        WHEN d.AGE < 25 THEN '<25'
        WHEN d.AGE < 35 THEN '25-34'
        WHEN d.AGE < 45 THEN '35-44'
        WHEN d.AGE < 55 THEN '45-54'
        WHEN d.AGE < 65 THEN '55-64'
        ELSE '65+' END                       AS age_band,
    COUNT(*)                                 AS n_clients,
    SUM(t.DEFAULT_FLAG)                      AS n_defaults,
    ROUND(AVG(t.DEFAULT_FLAG) * 100.0, 2)    AS default_rate_pct
FROM client_demographics d
JOIN target t USING (CLIENT_ID)
GROUP BY age_band
ORDER BY MIN(d.AGE);

-- :name default_rate_by_pay0
SELECT
    cb.PAY_0                                 AS pay_status,
    COUNT(*)                                 AS n_clients,
    SUM(t.DEFAULT_FLAG)                      AS n_defaults,
    ROUND(AVG(t.DEFAULT_FLAG) * 100.0, 2)    AS default_rate_pct
FROM credit_behaviour cb
JOIN target t USING (CLIENT_ID)
GROUP BY cb.PAY_0
ORDER BY cb.PAY_0;

-- :name limit_summary_by_default
SELECT
    t.DEFAULT_FLAG                           AS default_flag,
    COUNT(*)                                 AS n_clients,
    ROUND(AVG(cb.LIMIT_BAL), 0)              AS mean_limit,
    ROUND(MIN(cb.LIMIT_BAL), 0)              AS min_limit,
    ROUND(MAX(cb.LIMIT_BAL), 0)              AS max_limit
FROM credit_behaviour cb
JOIN target t USING (CLIENT_ID)
GROUP BY t.DEFAULT_FLAG;
