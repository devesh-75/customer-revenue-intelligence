"""
Forecasts monthly revenue for the next 6 months using Holt-Winters
triple exponential smoothing (additive trend and seasonality).

Falls back to a lightweight manual implementation of Holt-Winters if
statsmodels is not installed, so the pipeline never breaks on a missing
optional dependency.

Usage:
    python src/revenue_forecasting.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
for d in (CHARTS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

FORECAST_HORIZON = 6
SEASONAL_PERIOD = 12
HOLDOUT_MONTHS = 6


def manual_holt_winters(series, season_length, horizon, alpha=0.3, beta=0.1, gamma=0.2):
    """Additive Holt-Winters implemented from scratch with numpy only."""
    n = len(series)
    if n < 2 * season_length:
        # not enough history for seasonality; fall back to linear trend
        x = np.arange(n)
        coeffs = np.polyfit(x, series, 1)
        future_x = np.arange(n, n + horizon)
        return np.polyval(coeffs, future_x)

    level = np.mean(series[:season_length])
    trend = (np.mean(series[season_length:2 * season_length]) - np.mean(series[:season_length])) / season_length
    seasonal = [series[i] - level for i in range(season_length)]

    levels, trends = [level], [trend]
    seasonals = list(seasonal)

    for t in range(n):
        s_idx = t % season_length
        if t < len(seasonals):
            season_est = seasonals[s_idx]
        else:
            season_est = seasonals[s_idx]

        last_level = levels[-1]
        last_trend = trends[-1]

        new_level = alpha * (series[t] - season_est) + (1 - alpha) * (last_level + last_trend)
        new_trend = beta * (new_level - last_level) + (1 - beta) * last_trend
        new_season = gamma * (series[t] - new_level) + (1 - gamma) * season_est

        levels.append(new_level)
        trends.append(new_trend)
        seasonals[s_idx] = new_season

    final_level, final_trend = levels[-1], trends[-1]
    forecast = []
    for h in range(1, horizon + 1):
        s_idx = (n + h - 1) % season_length
        forecast.append(final_level + h * final_trend + seasonals[s_idx])
    return np.array(forecast)


def try_statsmodels(series, season_length, horizon):
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(
            series, trend="add", seasonal="add" if len(series) >= 2 * season_length else None,
            seasonal_periods=season_length if len(series) >= 2 * season_length else None,
        ).fit()
        return model.forecast(horizon).values
    except Exception:
        return None


def mape(actual, predicted):
    actual, predicted = np.array(actual), np.array(predicted)
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def main():
    txns = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv", parse_dates=["transaction_date"])
    monthly_revenue = txns.set_index("transaction_date").resample("MS")["revenue"].sum()
    monthly_revenue = monthly_revenue[monthly_revenue.index < monthly_revenue.index.max()]  # drop partial last month

    series = monthly_revenue.values

    # holdout validation
    train_series = series[:-HOLDOUT_MONTHS]
    holdout_actual = series[-HOLDOUT_MONTHS:]

    holdout_forecast = try_statsmodels(train_series, SEASONAL_PERIOD, HOLDOUT_MONTHS)
    engine_used = "statsmodels ExponentialSmoothing"
    if holdout_forecast is None:
        holdout_forecast = manual_holt_winters(train_series, SEASONAL_PERIOD, HOLDOUT_MONTHS)
        engine_used = "manual Holt-Winters implementation"

    mae = float(np.mean(np.abs(holdout_actual - holdout_forecast)))
    rmse = float(np.sqrt(np.mean((holdout_actual - holdout_forecast) ** 2)))
    mape_val = mape(holdout_actual, holdout_forecast)

    # final forecast using the full history
    future_forecast = try_statsmodels(series, SEASONAL_PERIOD, FORECAST_HORIZON)
    if future_forecast is None:
        future_forecast = manual_holt_winters(series, SEASONAL_PERIOD, FORECAST_HORIZON)

    last_date = monthly_revenue.index.max()
    future_dates = pd.date_range(last_date + pd.DateOffset(months=1), periods=FORECAST_HORIZON, freq="MS")

    residual_std = np.std(holdout_actual - holdout_forecast)
    forecast_df = pd.DataFrame({
        "month": future_dates,
        "forecast_revenue": np.round(future_forecast, 2),
        "lower_ci_95": np.round(future_forecast - 1.96 * residual_std, 2),
        "upper_ci_95": np.round(future_forecast + 1.96 * residual_std, 2),
    })
    forecast_df.to_csv(PROCESSED_DIR / "revenue_forecast.csv", index=False)

    monthly_revenue.rename("actual_revenue").to_csv(PROCESSED_DIR / "monthly_revenue_history.csv")

    metrics = {
        "engine": engine_used,
        "holdout_months": HOLDOUT_MONTHS,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape_val, 2),
    }
    pd.Series(metrics).to_csv(REPORTS_DIR / "forecast_accuracy_metrics.csv")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(monthly_revenue.index, monthly_revenue.values, label="Historical Revenue", color="#1f77b4")
    ax.plot(forecast_df["month"], forecast_df["forecast_revenue"], label="Forecast", color="#d62728", linestyle="--", marker="o")
    ax.fill_between(forecast_df["month"], forecast_df["lower_ci_95"], forecast_df["upper_ci_95"],
                     color="#d62728", alpha=0.15, label="95% Confidence Interval")
    ax.set_title("Monthly Revenue: Historical and 6-Month Forecast")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "revenue_forecast.png", dpi=150)
    plt.close(fig)

    print(f"Forecast engine: {engine_used}")
    print(f"Holdout MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | MAPE: {mape_val:.2f}%")
    print(forecast_df.to_string(index=False))


if __name__ == "__main__":
    main()
