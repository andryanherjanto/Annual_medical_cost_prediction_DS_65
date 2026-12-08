# Annual Medical Cost Estimator

A Streamlit app that estimates a person's **annual medical cost (USD)** from insurance, claims and health information. Built as a course project (Digital Skola, Group 4) on the Kaggle *Medical Insurance Cost Prediction* dataset (100,000 rows).

**Live demo:** [https://annualmedicalcost.streamlit.app](https://annualmedicalcost.streamlit.app)  

> For learning purposes only. This is not medical, insurance or financial advice.

## How it works
1. The user enters 14 inputs (age, smoker status, chronic condition, blood pressure, HbA1c, medications, premium, claims, risk score, visits, hospital days, procedures).
2. `app.py` turns age into an age group using `featurelib.py` (the same rule used in training).
3. A saved scikit-learn pipeline (`cost_model.pkl`: preprocessing + Gradient Boosting Regressor) returns the estimate.

## Model
- 12 regression algorithms were compared (baseline, linear, Ridge, Lasso, Decision Tree, KNN, Random Forest, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, MLP) with 5-fold cross-validation and an 80/20 train/test split.
- **Selected: Gradient Boosting Regressor**: R² (test) = 0.947, MAPE (test) = 15.1%, with a small train/test gap.
- Features were chosen with information gain (noise floor), correlation and VIF checks.

## Limitations
- The model relies heavily on `annual_premium`. Without it, R² dropped to about 0.62 in early tests.
- Predictions are off by about 15% on average; very high costs tend to be under-predicted.
- Hyperparameters were not tuned for the model comparison.
- Trained on a public Kaggle dataset, so it should be re-validated before use on real data.

## Project files
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `featurelib.py` | Column list and age-group rule shared with training |
| `cost_model.pkl` | Trained scikit-learn pipeline |
| `requirements.txt` | Python dependencies (versions match the training environment) |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data source
Kaggle: *Medical Insurance Cost Prediction* (`medical_insurance.csv`).
