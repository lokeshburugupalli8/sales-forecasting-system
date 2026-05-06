import pandas as pd
from src.preprocess import load_and_preprocess
from src.feature_engineering import create_features
from src.visualize import plot_model_comparison
from src.train_models import (
    train_xgboost,
    train_prophet,
    train_sarima,
    train_lstm
)
# load data
df = load_and_preprocess('data/sales data.csv')

print("Dataset Loaded")
print(df.head())

# feature engineering
df = create_features(df)

print("Features Created")

# train-validation split
split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
valid = df.iloc[split_index:]

# feature columns
features = [
    'lag_1',
    'lag_2',
    'lag_4',
    'rolling_mean_4',
    'rolling_std_4',
    'month',
    'week',
    'quarter',
    'is_holiday'
]

# train models
_, xgb_rmse = train_xgboost(
    train,
    valid,
    features
)

_, prophet_rmse = train_prophet(df)

_, sarima_rmse = train_sarima(df)

_, lstm_rmse = train_lstm(df)

results = pd.DataFrame({

    'Model': [
        'XGBoost',
        'Prophet',
        'SARIMA',
        'LSTM'
    ],

    'RMSE': [
        xgb_rmse,
        prophet_rmse,
        sarima_rmse,
        lstm_rmse
    ]
})

# sort by performance
results = results.sort_values('RMSE')

print("\nMODEL COMPARISON")
print(results)

# best model
best_model = results.iloc[0]

print("\nBEST MODEL:")
print(best_model)

# plot comparison
plot_model_comparison(results)

print("Training Complete")