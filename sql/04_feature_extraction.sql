-- =============================================================================
-- Master feature-extraction query (Chapter 3, §3.4)
-- Joins the three normalised tables into the analytical dataset that is
-- handed off to the Python preprocessing layer.
-- =============================================================================

-- :name analytical_dataset
SELECT
    d.CLIENT_ID,
    d.SEX,
    d.AGE,
    d.EDUCATION,
    d.MARRIAGE,
    cb.LIMIT_BAL,
    cb.PAY_0, cb.PAY_2, cb.PAY_3, cb.PAY_4, cb.PAY_5, cb.PAY_6,
    cb.BILL_AMT1, cb.BILL_AMT2, cb.BILL_AMT3,
    cb.BILL_AMT4, cb.BILL_AMT5, cb.BILL_AMT6,
    cb.PAY_AMT1,  cb.PAY_AMT2,  cb.PAY_AMT3,
    cb.PAY_AMT4,  cb.PAY_AMT5,  cb.PAY_AMT6,
    t.DEFAULT_FLAG AS DEFAULT_PAYMENT_NEXT_MONTH
FROM client_demographics d
JOIN credit_behaviour    cb USING (CLIENT_ID)
JOIN target              t  USING (CLIENT_ID);
