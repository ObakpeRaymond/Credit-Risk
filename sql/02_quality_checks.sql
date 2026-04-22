-- =============================================================================
-- Data-quality validation queries (Chapter 3, §3.4)
-- Each query returns a single named metric so that the orchestrator can
-- assemble Table 4.1 (SQL Data-Quality Report).
-- =============================================================================

-- :name total_records
SELECT COUNT(*) AS metric_value FROM client_demographics;

-- :name duplicate_client_ids
SELECT COUNT(*) - COUNT(DISTINCT CLIENT_ID) AS metric_value FROM client_demographics;

-- :name missing_demographics
SELECT SUM(CASE WHEN SEX IS NULL OR AGE IS NULL OR EDUCATION IS NULL OR MARRIAGE IS NULL THEN 1 ELSE 0 END) AS metric_value
FROM client_demographics;

-- :name undocumented_education
SELECT COUNT(*) AS metric_value FROM client_demographics WHERE EDUCATION NOT IN (1, 2, 3, 4);

-- :name undocumented_marriage
SELECT COUNT(*) AS metric_value FROM client_demographics WHERE MARRIAGE NOT IN (1, 2, 3);

-- :name undocumented_pay_codes
SELECT COUNT(*) AS metric_value FROM credit_behaviour
WHERE PAY_0 IN (-2, 0) OR PAY_2 IN (-2, 0) OR PAY_3 IN (-2, 0)
   OR PAY_4 IN (-2, 0) OR PAY_5 IN (-2, 0) OR PAY_6 IN (-2, 0);

-- :name zero_limit_records
SELECT COUNT(*) AS metric_value FROM credit_behaviour WHERE LIMIT_BAL <= 0;

-- :name min_limit
SELECT MIN(LIMIT_BAL) AS metric_value FROM credit_behaviour;

-- :name max_limit
SELECT MAX(LIMIT_BAL) AS metric_value FROM credit_behaviour;

-- :name default_rate_pct
SELECT ROUND(AVG(DEFAULT_FLAG) * 100.0, 2) AS metric_value FROM target;

-- :name n_defaults
SELECT SUM(DEFAULT_FLAG) AS metric_value FROM target;

-- :name referential_integrity_breaches
SELECT
    (SELECT COUNT(*) FROM credit_behaviour cb
        WHERE NOT EXISTS (SELECT 1 FROM client_demographics d WHERE d.CLIENT_ID = cb.CLIENT_ID))
  + (SELECT COUNT(*) FROM target t
        WHERE NOT EXISTS (SELECT 1 FROM client_demographics d WHERE d.CLIENT_ID = t.CLIENT_ID))
  AS metric_value;
