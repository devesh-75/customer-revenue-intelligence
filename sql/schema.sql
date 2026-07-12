-- Customer Revenue Intelligence & Churn Analytics Platform
-- PostgreSQL schema

DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id                    VARCHAR(20) PRIMARY KEY,
    signup_date                    DATE NOT NULL,
    age_group                      VARCHAR(10),
    gender                         VARCHAR(10),
    city                           VARCHAR(50),
    customer_acquisition_channel   VARCHAR(50),
    membership_tier                VARCHAR(20) CHECK (membership_tier IN ('Basic','Silver','Gold','Platinum'))
);

CREATE TABLE transactions (
    transaction_id      VARCHAR(20) PRIMARY KEY,
    customer_id         VARCHAR(20) NOT NULL REFERENCES customers(customer_id),
    transaction_date    DATE NOT NULL,
    product_id          VARCHAR(20) NOT NULL,
    product_category     VARCHAR(50) NOT NULL,
    quantity             INTEGER NOT NULL CHECK (quantity > 0),
    unit_price           NUMERIC(12,2) NOT NULL CHECK (unit_price >= 0),
    discount              NUMERIC(12,2) NOT NULL DEFAULT 0 CHECK (discount >= 0),
    revenue               NUMERIC(12,2) NOT NULL CHECK (revenue >= 0),
    cost                   NUMERIC(12,2) NOT NULL CHECK (cost >= 0),
    profit                  NUMERIC(12,2) NOT NULL
);

CREATE INDEX idx_transactions_customer_id ON transactions(customer_id);
CREATE INDEX idx_transactions_date ON transactions(transaction_date);
CREATE INDEX idx_transactions_category ON transactions(product_category);
CREATE INDEX idx_customers_tier ON customers(membership_tier);
CREATE INDEX idx_customers_channel ON customers(customer_acquisition_channel);
