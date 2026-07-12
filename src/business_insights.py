"""
Reads outputs from every prior module and generates a plain-text business
recommendations report grounded in the actual computed numbers.

Usage:
    python src/business_insights.py
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"


def main():
    rfm_summary = pd.read_csv(REPORTS_DIR / "rfm_segment_summary.csv")
    risk_by_segment = pd.read_csv(REPORTS_DIR / "revenue_at_risk_by_segment.csv")
    clv_summary = pd.read_csv(REPORTS_DIR / "clv_tier_summary.csv")
    risk_statement = (REPORTS_DIR / "revenue_at_risk_statement.txt").read_text()
    forecast = pd.read_csv(PROCESSED_DIR / "revenue_forecast.csv")
    churn_metrics = pd.read_json(REPORTS_DIR / "churn_model_metrics.json", typ="series")

    top_at_risk_segment = risk_by_segment.sort_values("revenue_at_risk", ascending=False).iloc[0]
    top_clv_tier = clv_summary.sort_values("avg_clv", ascending=False).iloc[0]
    at_risk_segment_row = rfm_summary[rfm_summary["segment"] == "At Risk"]
    forecast_total = forecast["forecast_revenue"].sum()

    best_model = churn_metrics["best_model"]
    best_metrics = churn_metrics[best_model]

    lines = []
    lines.append("BUSINESS RECOMMENDATIONS")
    lines.append("=" * 60)
    lines.append("")
    lines.append("1. Revenue-at-Risk Priority")
    lines.append(f"   {risk_statement}")
    lines.append(f"   The '{top_at_risk_segment['segment']}' segment carries the largest revenue at "
                 f"risk (Rs {top_at_risk_segment['revenue_at_risk']:,.0f}). Retention offers should be "
                 f"prioritized here first.")
    lines.append("")
    lines.append("2. Segment Targeting")
    if not at_risk_segment_row.empty:
        row = at_risk_segment_row.iloc[0]
        lines.append(f"   The 'At Risk' RFM segment holds {int(row['customer_count']):,} customers "
                     f"contributing Rs {row['total_revenue']:,.0f} in historical revenue "
                     f"({row['revenue_share_pct']}% of total). Personalized win-back campaigns "
                     f"for this group offer the best return relative to acquisition spend.")
    lines.append("")
    lines.append("3. CLV-Driven Investment")
    lines.append(f"   The '{top_clv_tier['clv_tier']}' CLV tier averages Rs {top_clv_tier['avg_clv']:,.0f} "
                 f"per customer. Retention spend should scale with CLV tier rather than being "
                 f"applied uniformly, since Bronze-tier customers have materially lower expected "
                 f"future value.")
    lines.append("")
    lines.append("4. Churn Model Reliability")
    lines.append(f"   The {best_model.replace('_', ' ')} model achieved a ROC-AUC of "
                 f"{best_metrics['roc_auc']} and recall of {best_metrics['recall']} on held-out data. "
                 f"This is strong enough to prioritize outreach lists but should be paired with human "
                 f"judgment for borderline (Medium Risk) customers.")
    lines.append("")
    lines.append("5. Revenue Outlook")
    lines.append(f"   The 6-month forecast projects approximately Rs {forecast_total:,.0f} in cumulative "
                 f"revenue. Given the size of revenue currently at risk, realizing this forecast depends "
                 f"materially on successful retention of Critical and High Risk customers.")
    lines.append("")
    lines.append("6. Operational Actions")
    lines.append("   - Route the top-200 customers in retention_action_list_top200.csv to the retention "
                 "team this week, ordered by retention_priority_score.")
    lines.append("   - Avoid blanket discounting for Hibernating/Lost segments; their expected future "
                 "value is too low to justify broad-based offers.")
    lines.append("   - Re-evaluate acquisition channel spend against the CLV each channel produces, "
                 "not just initial conversion volume.")

    report_text = "\n".join(lines)
    (REPORTS_DIR / "business_recommendations.txt").write_text(report_text)
    print(report_text)


if __name__ == "__main__":
    main()
