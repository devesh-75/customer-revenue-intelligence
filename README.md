# Customer Revenue Intelligence & Churn Analytics Platform

An end-to-end analytics platform that turns raw transaction data into
customer segmentation, churn predictions, a revenue-at-risk score, and a
6-month revenue forecast, all surfaced through an interactive Streamlit
dashboard.

## Business Problem

Retail and subscription businesses lose revenue quietly: a customer stops
buying weeks before anyone notices, and by the time a discount offer goes
out, the relationship is already cold. Most teams can see *who churned*
in hindsight, but few can answer, in dollars, *how much revenue is about
to walk out the door* and *which customers deserve attention first*.

This project builds that capability from raw transactions: it segments
customers, predicts who is likely to churn, and converts that prediction
into a ranked, revenue-weighted retention action list.

## Key Business Questions Answered

- Which customers are most valuable, and which are most likely to churn?
- What behavioral factors actually drive churn?
- How much future revenue is at risk right now, and where is it concentrated?
- Which RFM segments and CLV tiers should retention budget go to first?
- Which acquisition cohorts retain well, and which don't?
- What does the next 6 months of revenue look like?

## Analytics Workflow

```mermaid
flowchart LR
    A[Raw Transactions & Customers] --> B[Data Cleaning & Validation]
    B --> C[SQL Analysis]
    B --> D[Exploratory Data Analysis]
    B --> E[Feature Engineering]
    E --> F[RFM Segmentation]
    E --> G[Cohort Analysis]
    E --> H[Customer Lifetime Value]
    E --> I[Churn Prediction Model]
    I --> J[Revenue-at-Risk Engine]
    F --> J
    H --> J
    B --> K[Revenue Forecasting]
    F --> L[Streamlit Dashboard]
    I --> L
    J --> L
    G --> L
    K --> L
    J --> M[Business Recommendations]
```

## Tech Stack

| Layer | Tools |
|---|---|
| Data processing | Python, Pandas, NumPy |
| Database analysis | PostgreSQL-compatible SQL |
| Machine learning | scikit-learn (Logistic Regression, Gradient Boosting) |
| Forecasting | statsmodels Holt-Winters (with a dependency-free numpy fallback) |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Model persistence | Joblib |

## Dataset

The repository ships with a synthetic dataset generator (`src/generate_data.py`)
that produces **7,000 customers** and roughly **90,000-91,000 transactions**
(after cleaning) spanning 2023-2025. Generation uses a fixed random seed
(42) for reproducibility.

Customer fields: `customer_id`, `signup_date`, `age_group`, `gender`, `city`,
`customer_acquisition_channel`, `membership_tier`.

Transaction fields: `transaction_id`, `customer_id`, `transaction_date`,
`product_id`, `product_category`, `quantity`, `unit_price`, `discount`,
`revenue`, `cost`, `profit`.

The generator also injects a small amount of realistic data-quality noise
(duplicate rows, missing discounts, invalid quantities) so the cleaning
module in `src/data_cleaning.py` has genuine issues to catch and document,
rather than operating on pre-cleaned data.

**Churn definition:** a customer is labeled churned if they made no purchase
in the final 90 days of the observation window. All churn features are
computed strictly from transactions before that 90-day cutoff, so the
model cannot see into the window it's predicting - there is no target
leakage.

## Key Analytical Techniques

**RFM Segmentation** (`src/rfm_analysis.py`) scores every customer 1-5 on
Recency, Frequency, and Monetary value using quintile ranking, then maps the
resulting score combinations to eight business segments (Champions, Loyal
Customers, At Risk, Cannot Lose Them, Hibernating, Lost, and others).

**Cohort Analysis** (`src/cohort_analysis.py`) groups customers by the month
of their first purchase and tracks what fraction of each cohort is still
active in each subsequent month, producing a retention heatmap.

**Customer Lifetime Value** (`src/clv_analysis.py`) uses the interpretable
formula `CLV = Average Order Value x Purchase Frequency x Expected Lifespan`,
where expected lifespan is a documented assumption tied to membership tier
(12-36 months). Customers are bucketed into Bronze/Silver/Gold/Platinum
tiers by CLV quartile.

**Churn Modeling** (`src/churn_model.py`) trains a Logistic Regression
baseline and a Gradient Boosting classifier on pre-cutoff behavioral
features, using `class_weight="balanced"` to handle class imbalance without
resampling. The stronger model by ROC-AUC is selected automatically and
persisted with Joblib.

**Revenue-at-Risk Engine** (`src/revenue_at_risk.py`) - the core
differentiator - multiplies each customer's predicted churn probability by
their expected 12-month future revenue (derived from CLV) to produce a
dollar figure for revenue currently at risk. It combines churn probability,
revenue at risk, CLV, and RFM segment into a single retention-priority
score used to rank the outreach list.

## Model Evaluation (Actual Results)

Computed on a 25% held-out test split, stratified by churn label:

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.717 | 0.544 | 0.635 | 0.586 |
| **Gradient Boosting (selected)** | **0.765** | **0.636** | **0.543** | **0.586** |

Full metrics, including the confusion matrix, are saved to
`outputs/reports/churn_model_metrics.json`. Feature importances are in
`outputs/reports/churn_feature_importance.csv`.

Forecast holdout validation (last 6 months of history held out):
MAE ~6.21M, RMSE ~7.87M, MAPE ~21.9% (see
`outputs/reports/forecast_accuracy_metrics.csv`). This is an honest
result for a compact synthetic series with limited seasonal cycles - it is
reported here rather than smoothed over.

## Key Findings (From Actual Generated Outputs)

- Revenue-at-risk statement (dynamically generated, see
  `outputs/reports/revenue_at_risk_statement.txt`): approximately
  **Rs 149.4 million** in projected 12-month revenue is currently at risk,
  concentrated in 448 high-value (Gold/Platinum CLV) customers with High or
  Critical churn probability.
- The **Cannot Lose Them** and **Champions** segments carry the largest
  absolute revenue at risk, despite being smaller in customer count than
  segments like Potential Loyalists - concentration matters more than volume.
- The top 10% of customers by revenue generate roughly **52%** of total
  transaction revenue (see the Pareto chart in `outputs/charts/`).
- Platinum-tier customers average **~Rs 419,000** in CLV versus **~Rs 7,100**
  for Bronze tier - a ~59x spread that should directly inform retention
  budget allocation.

All figures above are pulled from generated CSV/JSON outputs, not
hand-typed, so re-running the pipeline with different data will update
them automatically.

## Dashboard

`dashboard/app.py` is a Streamlit application with seven sections:
Executive Overview, Customer Segmentation, Churn Intelligence, Revenue at
Risk, Cohort Retention, Revenue Forecasting, and Business Recommendations.
Filters for date range, customer segment, risk category, and acquisition
channel are available in the sidebar. Every number shown is loaded from the
CSV/JSON files produced by the `src/` pipeline - nothing is hardcoded.

## Project Structure

```
customer-revenue-intelligence/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   ├── raw/                  # generated by generate_data.py
│   └── processed/            # cleaned + derived datasets
├── sql/
│   ├── schema.sql
│   └── business_queries.sql
├── src/
│   ├── generate_data.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── eda.py
│   ├── rfm_analysis.py
│   ├── cohort_analysis.py
│   ├── clv_analysis.py
│   ├── churn_model.py
│   ├── revenue_at_risk.py
│   ├── revenue_forecasting.py
│   └── business_insights.py
├── dashboard/
│   └── app.py
├── models/                   # saved churn_model.pkl
├── outputs/
│   ├── charts/
│   ├── reports/
│   └── predictions/
└── notebooks/
    └── exploratory_analysis.ipynb
```

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Project

Run the pipeline in order (each stage reads the previous stage's output):

```bash
python src/generate_data.py
python src/data_cleaning.py
python src/feature_engineering.py
python src/eda.py
python src/rfm_analysis.py
python src/cohort_analysis.py
python src/clv_analysis.py
python src/churn_model.py
python src/revenue_at_risk.py
python src/revenue_forecasting.py
python src/business_insights.py
```

Then launch the dashboard:

```bash
streamlit run dashboard/app.py
```

To explore the SQL layer, load `data/processed/customers_clean.csv` and
`transactions_clean.csv` into a PostgreSQL database using `sql/schema.sql`,
then run the queries in `sql/business_queries.sql`.

## SQL Highlights

`sql/business_queries.sql` contains 12 analytical queries covering top
customers by revenue, month-over-month growth via `LAG()`, category
profitability, customer percentile ranking via `PERCENT_RANK()`, declining
purchase behavior, high-value customers going inactive, and more -
using CTEs, window functions, and `CASE` expressions throughout.

## Business Impact

By converting churn probability into a dollar figure and ranking customers
on a combined retention-priority score, this project lets a retention team
work a short, ordered list (`outputs/predictions/retention_action_list_top200.csv`)
instead of guessing which of thousands of "at risk" customers to call first.

## Limitations

- The dataset is synthetic; churn signal is realistic but was generated
  with a documented latent-propensity model rather than observed from a
  real business, so absolute figures should be read as illustrative of
  the *method*, not a real company's numbers.
- The forecast holdout MAPE (~22%) reflects a genuinely limited number of
  seasonal cycles (3 years of monthly data); a production deployment with
  more history would likely see tighter intervals.
- Expected customer lifespan in the CLV formula is a documented assumption
  tied to membership tier, not a fitted survival model - this keeps the
  formula auditable but is a simplification.

## Future Improvements

- Replace the tier-based CLV lifespan assumption with a fitted survival
  or BG/NBD model.
- Add SHAP-based explanations per customer for the churn model.
- Support incremental/streaming data updates instead of full batch reruns.
- Add automated tests for the SQL query outputs against the pandas outputs.
