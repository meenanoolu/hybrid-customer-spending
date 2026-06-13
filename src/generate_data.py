"""
generate_data.py
Creates a synthetic customer dataset and saves it to data/customers.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1000

age = np.random.randint(18, 70, N)
annual_income = np.random.normal(50000, 20000, N).clip(10000, 200000)
visits_per_month = np.random.poisson(4, N)
loyalty_years = np.random.randint(0, 15, N)

# Underlying "true" spending behaviour with some non-linearity + noise,
# so that clustering + regression actually has something to find.
base_spend = (
    0.15 * annual_income
    + 50 * visits_per_month
    + 30 * loyalty_years
    + 200 * (age < 30)          # younger customers spend a bit more on average
    + np.random.normal(0, 800, N)
)

monthly_spending = base_spend / 12
monthly_spending = monthly_spending.clip(min=50)

df = pd.DataFrame({
    "customer_id": range(1, N + 1),
    "age": age,
    "annual_income": annual_income.round(2),
    "visits_per_month": visits_per_month,
    "loyalty_years": loyalty_years,
    "monthly_spending": monthly_spending.round(2),
})

df.to_csv("data/customers.csv", index=False)
print(f"Saved {len(df)} rows to data/customers.csv")
print(df.head())
