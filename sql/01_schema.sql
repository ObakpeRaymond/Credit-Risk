-- =============================================================================
-- Schema for the UCI Credit Card Default analytical database (Chapter 3, §3.4)
-- Three normalised tables linked by CLIENT_ID, mirroring the relational
-- architecture typical of a retail-banking credit-risk warehouse.
-- =============================================================================

DROP TABLE IF EXISTS target;
DROP TABLE IF EXISTS credit_behaviour;
DROP TABLE IF EXISTS client_demographics;

-- ------------------------------------------------------------------ DEMOGRAPHICS
CREATE TABLE client_demographics (
    CLIENT_ID  INTEGER PRIMARY KEY,
    SEX        INTEGER NOT NULL CHECK (SEX IN (1, 2)),
    AGE        INTEGER NOT NULL CHECK (AGE BETWEEN 18 AND 100),
    EDUCATION  INTEGER NOT NULL,                 -- 0..6 (0/5/6 are undocumented)
    MARRIAGE   INTEGER NOT NULL                  -- 0..3 (0 is undocumented)
);

-- -------------------------------------------------------------- CREDIT BEHAVIOUR
CREATE TABLE credit_behaviour (
    CLIENT_ID  INTEGER PRIMARY KEY,
    LIMIT_BAL  REAL    NOT NULL,
    PAY_0      INTEGER NOT NULL,
    PAY_2      INTEGER NOT NULL,
    PAY_3      INTEGER NOT NULL,
    PAY_4      INTEGER NOT NULL,
    PAY_5      INTEGER NOT NULL,
    PAY_6      INTEGER NOT NULL,
    BILL_AMT1  REAL    NOT NULL,
    BILL_AMT2  REAL    NOT NULL,
    BILL_AMT3  REAL    NOT NULL,
    BILL_AMT4  REAL    NOT NULL,
    BILL_AMT5  REAL    NOT NULL,
    BILL_AMT6  REAL    NOT NULL,
    PAY_AMT1   REAL    NOT NULL,
    PAY_AMT2   REAL    NOT NULL,
    PAY_AMT3   REAL    NOT NULL,
    PAY_AMT4   REAL    NOT NULL,
    PAY_AMT5   REAL    NOT NULL,
    PAY_AMT6   REAL    NOT NULL,
    FOREIGN KEY (CLIENT_ID) REFERENCES client_demographics (CLIENT_ID)
);

-- ---------------------------------------------------------------------- TARGET
CREATE TABLE target (
    CLIENT_ID  INTEGER PRIMARY KEY,
    DEFAULT_FLAG INTEGER NOT NULL CHECK (DEFAULT_FLAG IN (0, 1)),
    FOREIGN KEY (CLIENT_ID) REFERENCES client_demographics (CLIENT_ID)
);

CREATE INDEX IF NOT EXISTS ix_demo_sex   ON client_demographics (SEX);
CREATE INDEX IF NOT EXISTS ix_demo_age   ON client_demographics (AGE);
CREATE INDEX IF NOT EXISTS ix_target_flg ON target (DEFAULT_FLAG);
