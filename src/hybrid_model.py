"""
hybrid_model.py

Hybrid Model for Predicting Customer Spending
------------------------------------------------
Approach:
1. Use K-Means to cluster customers into behavioural segments based on
   features like age, income, visit frequency, and loyalty.
2. Add the resulting cluster label as a new feature.
3. Train a Linear Regression model on (original features + cluster label)
   to predict monthly spending.
4. Compare against plain Linear Regression, Random Forest, and Gradient
   Boosting baselines using R^2 and RMSE.

Run with:
    python src/hybrid_model.py
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error


FEATURES = ["age", "annual_income", "visits_per_month", "loyalty_years"]
TARGET = "monthly_spending"


def load_data(path="data/customers.csv"):
    return pd.read_csv(path)


def evaluate(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name:25s} R^2 = {r2:.4f}   RMSE = {rmse:.2f}")
    return r2, rmse


def main():
    df = load_data()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---- Scale features for clustering ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---- Step 1: K-Means clustering ----
    n_clusters = 4
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_clusters = kmeans.fit_predict(X_train_scaled)
    test_clusters = kmeans.predict(X_test_scaled)

    X_train_hybrid = X_train.copy()
    X_train_hybrid["cluster"] = train_clusters

    X_test_hybrid = X_test.copy()
    X_test_hybrid["cluster"] = test_clusters

    # ---- Step 2: Hybrid model (Linear Regression + cluster feature) ----
    hybrid_model = LinearRegression()
    hybrid_model.fit(X_train_hybrid, y_train)
    hybrid_preds = hybrid_model.predict(X_test_hybrid)

    # ---- Baselines ----
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    gb = GradientBoostingRegressor(random_state=42)
    gb.fit(X_train, y_train)
    gb_preds = gb.predict(X_test)

    # ---- Results ----
    print("\nModel performance on test set")
    print("-" * 50)
    results = {}
    results["Linear Regression"] = evaluate("Linear Regression", y_test, lr_preds)
    results["Random Forest"] = evaluate("Random Forest", y_test, rf_preds)
    results["Gradient Boosting"] = evaluate("Gradient Boosting", y_test, gb_preds)
    results["Hybrid (KMeans+LR)"] = evaluate("Hybrid (KMeans+LR)", y_test, hybrid_preds)

    best_baseline_r2 = max(results["Random Forest"][0], results["Gradient Boosting"][0])
    hybrid_r2 = results["Hybrid (KMeans+LR)"][0]
    improvement = (hybrid_r2 - best_baseline_r2) / abs(best_baseline_r2) * 100
    print("-" * 50)
    print(f"Hybrid model R^2 vs best baseline: {improvement:+.2f}% relative change")

    print("\nCluster sizes (train set):")
    print(pd.Series(train_clusters).value_counts().sort_index())


if __name__ == "__main__":
    main()
