from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
import joblib

def train_xgboost(train, valid, features):

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5
    )

    X_train = train[features]
    y_train = train['Total']

    X_valid = valid[features]
    y_valid = valid['Total']

    # train model
    model.fit(X_train, y_train)

    # predictions
    preds = model.predict(X_valid)

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(y_valid, preds)
    )

    print("XGBoost RMSE:", rmse)

    # save model
    joblib.dump(model, 'models/best_model.pkl')

    return model, rmse

from prophet import Prophet
from sklearn.metrics import mean_absolute_error

def train_prophet(df):

    prophet_df = df[['Date', 'Total']].copy()

    prophet_df.columns = ['ds', 'y']

    # train-validation split
    split_index = int(len(prophet_df) * 0.8)

    train = prophet_df.iloc[:split_index]
    valid = prophet_df.iloc[split_index:]

    # create model
    model = Prophet()

    # train
    model.fit(train)

    # future dataframe
    future = model.make_future_dataframe(
        periods=len(valid),
        freq='W'
    )

    # predictions
    forecast = model.predict(future)

    preds = forecast['yhat'].tail(len(valid)).values

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(
            valid['y'],
            preds
        )
    )

    print("Prophet RMSE:", rmse)

    return model, rmse


from statsmodels.tsa.statespace.sarimax import SARIMAX

def train_sarima(df):

    series = df.set_index('Date')['Total']

    # train-validation split
    split_index = int(len(series) * 0.8)

    train = series.iloc[:split_index]
    valid = series.iloc[split_index:]

    # SARIMA model
    model = SARIMAX(
        train,
        order=(1,1,1),
        seasonal_order=(1,1,1,12)
    )

    model_fit = model.fit(disp=False)

    # predictions
    preds = model_fit.forecast(
        steps=len(valid)
    )

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(
            valid,
            preds
        )
    )

    print("SARIMA RMSE:", rmse)

    return model_fit, rmse


from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import tensorflow as tf

def train_lstm(df):

    # use Total column
    data = df['Total'].values.reshape(-1, 1)

    # scale data
    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(data)

    # create sequences
    X = []
    y = []

    sequence_length = 4

    for i in range(sequence_length, len(scaled_data)):

        X.append(
            scaled_data[i-sequence_length:i]
        )

        y.append(
            scaled_data[i]
        )

    X = np.array(X)
    y = np.array(y)

    # train-validation split
    split_index = int(len(X) * 0.8)

    X_train = X[:split_index]
    X_valid = X[split_index:]

    y_train = y[:split_index]
    y_valid = y[split_index:]

    # build model
    model = Sequential([

        LSTM(
            50,
            activation='relu',
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        ),

        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # train
    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        verbose=0
    )

    # predictions
    preds = model.predict(X_valid)

    # inverse scaling
    preds = scaler.inverse_transform(preds)

    y_valid_actual = scaler.inverse_transform(y_valid)

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(
            y_valid_actual,
            preds
        )
    )

    print("LSTM RMSE:", rmse)

    return model, rmse