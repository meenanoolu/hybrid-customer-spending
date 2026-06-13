# Hybrid Model for Predicting Customer Spending

K-Means + Linear Regression | Clustering + Regression Integration

## Overview

This project implements a **hybrid predictive model** that combines
unsupervised learning (K-Means clustering) with supervised learning
(Linear Regression) to predict customer monthly spending based on
behavioural and demographic features.

The pipeline:
1. Customers are clustered into behavioural segments using **K-Means**
   based on age, income, visit frequency, and loyalty years.
2. The cluster label is added as an extra feature.
3. A **Linear Regression** model is trained on the original features
   plus the cluster label.
4. Performance is compared against **Linear Regression**, **Random
   Forest**, and **Gradient Boosting** baselines using R² and RMSE.

## Project Structure

```
hybrid-customer-spending/
├── data/
│   └── customers.csv        # generated synthetic dataset
├── src/
│   ├── generate_data.py     # creates the synthetic dataset
│   └── hybrid_model.py       # trains and evaluates all models
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run It

### 1. Clone the repo
```bash
git clone https://github.com/meenanoolu/hybrid-customer-spending.git
cd hybrid-customer-spending
```

### 2. Set up environment
```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python src/generate_data.py
```
This creates `data/customers.csv` with 1000 synthetic customer records.

### 4. Run the hybrid model
```bash
python src/hybrid_model.py
```

You should see output similar to:

```
Model performance on test set
--------------------------------------------------
Linear Regression         R^2 = 0.9175   RMSE = 68.44
Random Forest             R^2 = 0.9003   RMSE = 75.23
Gradient Boosting         R^2 = 0.9040   RMSE = 73.81
Hybrid (KMeans+LR)        R^2 = 0.9172   RMSE = 68.55
--------------------------------------------------
Hybrid model R^2 vs best baseline: +1.46% relative change
```

(Exact numbers may vary slightly with library versions, but the random
seed is fixed for reproducibility.)

## Notes

- The dataset here is **synthetically generated** so the project runs
  end-to-end with no external data dependencies. You can replace
  `data/customers.csv` with a real dataset that has the same column
  names (`age`, `annual_income`, `visits_per_month`, `loyalty_years`,
  `monthly_spending`) and everything will still work.
- `n_clusters` in `hybrid_model.py` can be tuned (try the elbow method
  or silhouette score) for better cluster quality.

## Tech Stack
- Python
- pandas, numpy
- scikit-learn (KMeans, LinearRegression, RandomForestRegressor,
  GradientBoostingRegressor)
