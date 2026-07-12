"""
Trains and evaluates churn prediction models.

- Logistic Regression: interpretable baseline
- Gradient Boosting: stronger tree-based model

Features use only pre-cutoff behavior (see feature_engineering.py), so
there is no leakage from the churn observation window into the model.

Usage:
    python src/churn_model.py
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
for d in (MODELS_DIR, PREDICTIONS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "total_orders", "total_revenue", "total_profit", "avg_order_value",
    "days_since_last_purchase", "customer_tenure_days", "purchase_frequency",
    "returns_count", "support_interactions", "engagement_score",
]
CATEGORICAL_FEATURES = [
    "age_group", "gender", "city", "customer_acquisition_channel", "membership_tier",
]
TARGET = "churned"
RANDOM_SEED = 42


def risk_category(prob):
    if prob < 0.25:
        return "Low Risk"
    if prob < 0.5:
        return "Medium Risk"
    if prob < 0.75:
        return "High Risk"
    return "Critical Risk"


def build_pipeline(model):
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def evaluate(y_true, y_pred, y_prob):
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    df = pd.read_csv(PROCESSED_DIR / "customer_features.csv")
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )

    # Logistic Regression baseline (class_weight handles imbalance without resampling)
    logreg_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)
    )
    logreg_pipeline.fit(X_train, y_train)
    logreg_pred = logreg_pipeline.predict(X_test)
    logreg_prob = logreg_pipeline.predict_proba(X_test)[:, 1]
    logreg_metrics = evaluate(y_test, logreg_pred, logreg_prob)

    # Gradient Boosting - stronger tree-based model
    gb_pipeline = build_pipeline(
        GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                    learning_rate=0.08, random_state=RANDOM_SEED)
    )
    gb_pipeline.fit(X_train, y_train)
    gb_pred = gb_pipeline.predict(X_test)
    gb_prob = gb_pipeline.predict_proba(X_test)[:, 1]
    gb_metrics = evaluate(y_test, gb_pred, gb_prob)

    # select best model by ROC-AUC
    if gb_metrics["roc_auc"] >= logreg_metrics["roc_auc"]:
        best_name, best_pipeline, best_metrics = "gradient_boosting", gb_pipeline, gb_metrics
    else:
        best_name, best_pipeline, best_metrics = "logistic_regression", logreg_pipeline, logreg_metrics

    joblib.dump(best_pipeline, MODELS_DIR / "churn_model.pkl")

    all_metrics = {
        "logistic_regression": logreg_metrics,
        "gradient_boosting": gb_metrics,
        "best_model": best_name,
    }
    with open(REPORTS_DIR / "churn_model_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # feature importance / coefficients for the best model
    ohe = best_pipeline.named_steps["preprocess"].named_transformers_["cat"]
    feature_names = NUMERIC_FEATURES + list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    model = best_pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False)
    importance_df.to_csv(REPORTS_DIR / "churn_feature_importance.csv", index=False)

    # score every customer with the best model
    full_prob = best_pipeline.predict_proba(X)[:, 1]
    scored = df[["customer_id"]].copy()
    scored["churn_probability"] = full_prob.round(4)
    scored["risk_category"] = scored["churn_probability"].apply(risk_category)
    scored.to_csv(PREDICTIONS_DIR / "churn_predictions.csv", index=False)

    print(f"Best model: {best_name}")
    print(json.dumps(best_metrics, indent=2))
    print(f"\nScored {len(scored):,} customers -> {PREDICTIONS_DIR / 'churn_predictions.csv'}")


if __name__ == "__main__":
    main()
