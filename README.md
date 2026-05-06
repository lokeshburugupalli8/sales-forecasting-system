# End-to-End Time Series Forecasting System with FastAPI

## Objective

This project builds an end-to-end time series forecasting system to predict the next 8 weeks of sales for each state using historical sales data.

The system:
- preprocesses and cleans data
- performs feature engineering
- trains multiple forecasting models
- compares model performance
- automatically selects the best model
- exposes predictions through a REST API

---

# Dataset

The dataset contains:
- State
- Date
- Total Sales
- Category

---

# Models Implemented

1. SARIMA
2. Facebook Prophet
3. XGBoost
4. LSTM

---

# Feature Engineering

The following features were created:

- Lag Features
  - lag_1
  - lag_2
  - lag_4

- Rolling Statistics
  - rolling_mean_4
  - rolling_std_4

- Date Features
  - month
  - week
  - quarter

- Holiday Indicators

---

# Evaluation Metrics

The models were evaluated using RMSE.

| Model | RMSE |
|------|------|
| XGBoost | 10.9M |
| LSTM | 29.3M |
| SARIMA | 216M |
| Prophet | 302M |

Best Model: XGBoost

---
# Model Comparison

The forecasting models were compared using Root Mean Squared Error (RMSE).

Observations:
- XGBoost achieved the best performance due to effective feature engineering using lag and rolling statistics.
- LSTM captured temporal patterns reasonably well but required higher computational resources.
- SARIMA handled seasonality but struggled with complex multi-state patterns.
- Prophet performed weaker on this dataset due to irregular sales variations.

The system automatically selected the best model based on RMSE values.

# Key Features

- End-to-end forecasting pipeline
- Automated preprocessing workflow
- Time-series aware train-validation split
- Multiple forecasting model comparison
- Automatic best model selection
- REST API integration using FastAPI
- Visualization of model performance

# API

FastAPI was used to expose forecasting endpoints.

## Run API

```bash
uvicorn api.app:app --reload
```

## Endpoints

### Home

```bash
GET /
```

### Forecast

```bash
GET /forecast/{state}
```

Example:

```bash
/forecast/Alabama
```

---

# Technologies Used

- Python
- Pandas
- Scikit-learn
- XGBoost
- TensorFlow
- Prophet
- Statsmodels
- FastAPI

---

# Project Structure

```text
sales-forecasting-system/
│
├── data/
├── src/
├── models/
├── api/
├── notebooks/
├── requirements.txt
├── README.md
└── main.py
```

---
# Final Results

Best Performing Model: XGBoost

Final RMSE Scores:
- XGBoost → 10.9M
- LSTM → 29.3M
- SARIMA → 216M
- Prophet → 302M

XGBoost was selected as the final production-ready forecasting model.

# Conclusion

Among all implemented models, XGBoost achieved the best forecasting performance due to its ability to effectively capture non-linear relationships and temporal patterns using engineered lag and rolling features.