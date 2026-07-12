"""
Streamlit dashboard for the Customer Revenue Intelligence & Churn Analytics
Platform. Loads generated outputs only - nothing here is hardcoded.

Run with:
    streamlit run dashboard/app.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

st.set_page_config(page_title="Customer Revenue Intelligence", layout="wide")


@st.cache_data
def load_data():
    txns = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["transaction_date"])
    customers = pd.read_csv(PROCESSED_DIR / "customers_clean.csv", parse_dates=["signup_date"])
    features = pd.read_csv(PROCESSED_DIR / "customer_features.csv")
    rfm = pd.read_csv(PROCESSED_DIR / "rfm_segments.csv")
    clv = pd.read_csv(PROCESSED_DIR / "clv_results.csv")
    churn = pd.read_csv(PREDICTIONS_DIR / "churn_predictions.csv")
    risk = pd.read_csv(PREDICTIONS_DIR / "revenue_at_risk.csv")
    retention_list = pd.read_csv(PREDICTIONS_DIR / "retention_action_list_top200.csv")
    forecast = pd.read_csv(PROCESSED_DIR / "revenue_forecast.csv", parse_dates=["month"])
    monthly_history = pd.read_csv(PROCESSED_DIR / "monthly_revenue_history.csv", parse_dates=["transaction_date"])
    cohort_retention = pd.read_csv(PROCESSED_DIR / "cohort_retention_matrix.csv", index_col=0)

    with open(REPORTS_DIR / "churn_model_metrics.json") as f:
        churn_metrics = json.load(f)
    risk_statement = (REPORTS_DIR / "revenue_at_risk_statement.txt").read_text()
    recommendations = (REPORTS_DIR / "business_recommendations.txt").read_text()
    forecast_accuracy = pd.read_csv(REPORTS_DIR / "forecast_accuracy_metrics.csv", index_col=0)

    merged = features.merge(rfm[["customer_id", "segment"]], on="customer_id", how="left")
    merged = merged.merge(clv[["customer_id", "clv", "clv_tier"]], on="customer_id", how="left")
    merged = merged.merge(churn[["customer_id", "churn_probability", "risk_category"]], on="customer_id", how="left")
    merged = merged.merge(risk[["customer_id", "revenue_at_risk", "retention_priority_score"]],
                          on="customer_id", how="left")

    return {
        "txns": txns, "customers": customers, "features": features, "merged": merged,
        "churn_metrics": churn_metrics, "risk_statement": risk_statement,
        "recommendations": recommendations, "retention_list": retention_list,
        "forecast": forecast, "monthly_history": monthly_history,
        "cohort_retention": cohort_retention, "forecast_accuracy": forecast_accuracy,
    }


data = load_data()
merged = data["merged"]

st.sidebar.title("Filters")
segments = ["All"] + sorted(merged["segment"].dropna().unique().tolist())
risk_cats = ["All"] + sorted(merged["risk_category"].dropna().unique().tolist())
categories = ["All"] + sorted(data["txns"]["product_category"].unique().tolist())
channels = ["All"] + sorted(merged["customer_acquisition_channel"].dropna().unique().tolist())

sel_segment = st.sidebar.selectbox("Customer Segment", segments)
sel_risk = st.sidebar.selectbox("Risk Category", risk_cats)
sel_channel = st.sidebar.selectbox("Acquisition Channel", channels)
date_min = data["txns"]["transaction_date"].min().date()
date_max = data["txns"]["transaction_date"].max().date()
sel_dates = st.sidebar.date_input("Transaction Date Range", (date_min, date_max),
                                   min_value=date_min, max_value=date_max)

filtered = merged.copy()
if sel_segment != "All":
    filtered = filtered[filtered["segment"] == sel_segment]
if sel_risk != "All":
    filtered = filtered[filtered["risk_category"] == sel_risk]
if sel_channel != "All":
    filtered = filtered[filtered["customer_acquisition_channel"] == sel_channel]

txns_filtered = data["txns"]
if isinstance(sel_dates, tuple) and len(sel_dates) == 2:
    txns_filtered = txns_filtered[
        (txns_filtered["transaction_date"].dt.date >= sel_dates[0])
        & (txns_filtered["transaction_date"].dt.date <= sel_dates[1])
    ]
if sel_channel != "All":
    channel_customers = merged.loc[merged["customer_acquisition_channel"] == sel_channel, "customer_id"]
    txns_filtered = txns_filtered[txns_filtered["customer_id"].isin(channel_customers)]

st.title("Customer Revenue Intelligence & Churn Analytics Platform")

tabs = st.tabs([
    "Executive Overview", "Customer Segmentation", "Churn Intelligence",
    "Revenue at Risk", "Cohort Retention", "Revenue Forecasting", "Business Recommendations",
])

# ---------------- Executive Overview ----------------
with tabs[0]:
    total_revenue = txns_filtered["revenue"].sum()
    total_profit = txns_filtered["profit"].sum()
    active_customers = txns_filtered["customer_id"].nunique()
    churn_rate = filtered["churned"].mean() if len(filtered) else 0
    aov = txns_filtered["revenue"].mean() if len(txns_filtered) else 0
    total_at_risk = filtered["revenue_at_risk"].sum()
    high_risk_high_value = filtered[
        (filtered["risk_category"].isin(["High Risk", "Critical Risk"]))
        & (filtered["clv_tier"].isin(["Gold", "Platinum"]))
    ].shape[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"Rs {total_revenue:,.0f}")
    c2.metric("Total Profit", f"Rs {total_profit:,.0f}")
    c3.metric("Active Customers", f"{active_customers:,}")
    c4.metric("Churn Rate", f"{churn_rate:.1%}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Avg Order Value", f"Rs {aov:,.0f}")
    c6.metric("Total Revenue at Risk", f"Rs {total_at_risk:,.0f}")
    c7.metric("High-Risk High-Value Customers", f"{high_risk_high_value:,}")

    monthly = txns_filtered.set_index("transaction_date").resample("MS")["revenue"].sum().reset_index()
    fig = px.line(monthly, x="transaction_date", y="revenue", title="Monthly Revenue Trend")
    st.plotly_chart(fig, use_container_width=True)

    cat_rev = txns_filtered.groupby("product_category")["revenue"].sum().sort_values(ascending=False).reset_index()
    fig2 = px.bar(cat_rev, x="product_category", y="revenue", title="Revenue by Product Category")
    st.plotly_chart(fig2, use_container_width=True)

# ---------------- Customer Segmentation ----------------
with tabs[1]:
    seg_summary = filtered.groupby("segment").agg(
        customers=("customer_id", "count"), avg_clv=("clv", "mean"), churn_rate=("churned", "mean")
    ).reset_index().sort_values("customers", ascending=False)

    col1, col2 = st.columns(2)
    fig3 = px.bar(seg_summary, x="segment", y="customers", title="Customer Count by Segment")
    col1.plotly_chart(fig3, use_container_width=True)

    fig4 = px.bar(seg_summary, x="segment", y="avg_clv", title="Average CLV by Segment")
    col2.plotly_chart(fig4, use_container_width=True)

    fig5 = px.bar(seg_summary, x="segment", y="churn_rate", title="Churn Rate by Segment")
    st.plotly_chart(fig5, use_container_width=True)

    st.dataframe(seg_summary, use_container_width=True)

# ---------------- Churn Intelligence ----------------
with tabs[2]:
    st.subheader("Model Performance")
    best_model = data["churn_metrics"]["best_model"]
    metrics = data["churn_metrics"][best_model]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC", metrics["roc_auc"])
    m2.metric("Precision", metrics["precision"])
    m3.metric("Recall", metrics["recall"])
    m4.metric("F1 Score", metrics["f1_score"])
    st.caption(f"Best model: {best_model.replace('_', ' ').title()}")

    risk_dist = filtered["risk_category"].value_counts().reset_index()
    risk_dist.columns = ["risk_category", "count"]
    fig6 = px.pie(risk_dist, names="risk_category", values="count", title="Customer Distribution by Risk Category")
    st.plotly_chart(fig6, use_container_width=True)

    try:
        importance = pd.read_csv(REPORTS_DIR / "churn_feature_importance.csv").head(15)
        fig7 = px.bar(importance, x="importance", y="feature", orientation="h",
                      title="Top Churn Drivers (Feature Importance)")
        fig7.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig7, use_container_width=True)
    except FileNotFoundError:
        st.info("Feature importance file not found.")

# ---------------- Revenue at Risk ----------------
with tabs[3]:
    st.info(data["risk_statement"])

    by_segment = filtered.groupby("segment")["revenue_at_risk"].sum().sort_values(ascending=False).reset_index()
    fig8 = px.bar(by_segment, x="segment", y="revenue_at_risk", title="Revenue at Risk by Segment")
    st.plotly_chart(fig8, use_container_width=True)

    by_risk = filtered.groupby("risk_category")["revenue_at_risk"].sum().sort_values(ascending=False).reset_index()
    fig9 = px.bar(by_risk, x="risk_category", y="revenue_at_risk", title="Revenue at Risk by Risk Category")
    st.plotly_chart(fig9, use_container_width=True)

    st.subheader("Top Retention Priority Customers")
    st.dataframe(data["retention_list"].head(50), use_container_width=True)

# ---------------- Cohort Retention ----------------
with tabs[4]:
    st.subheader("Monthly Retention by Acquisition Cohort")
    cohort = data["cohort_retention"].iloc[:, :12]
    fig10 = go.Figure(data=go.Heatmap(
        z=cohort.values, x=cohort.columns, y=cohort.index.astype(str),
        colorscale="Blues", zmin=0, zmax=1,
    ))
    fig10.update_layout(xaxis_title="Months Since First Purchase", yaxis_title="Cohort")
    st.plotly_chart(fig10, use_container_width=True)

# ---------------- Revenue Forecasting ----------------
with tabs[5]:
    hist = data["monthly_history"]
    fc = data["forecast"]
    fig11 = go.Figure()
    fig11.add_trace(go.Scatter(x=hist["transaction_date"], y=hist["actual_revenue"],
                               name="Historical Revenue", mode="lines"))
    fig11.add_trace(go.Scatter(x=fc["month"], y=fc["forecast_revenue"],
                               name="Forecast", mode="lines+markers", line=dict(dash="dash")))
    fig11.add_trace(go.Scatter(x=fc["month"], y=fc["upper_ci_95"], mode="lines",
                               line=dict(width=0), showlegend=False))
    fig11.add_trace(go.Scatter(x=fc["month"], y=fc["lower_ci_95"], mode="lines",
                               line=dict(width=0), fill="tonexty",
                               fillcolor="rgba(214,39,40,0.15)", name="95% CI"))
    fig11.update_layout(title="Monthly Revenue Forecast (6 Months)")
    st.plotly_chart(fig11, use_container_width=True)

    st.subheader("Forecast Accuracy (Holdout Validation)")
    st.dataframe(data["forecast_accuracy"], use_container_width=True)

# ---------------- Business Recommendations ----------------
with tabs[6]:
    st.text(data["recommendations"])
