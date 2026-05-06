import pandas as pd
import joblib

# load trained model
model = joblib.load(
    'models/best_model.pkl'
)

def predict_next_8_weeks(state_name):

    # dummy future predictions
    # (for assignment demo)

    forecast = []

    for i in range(1, 9):

        prediction = 120000000 + (i * 1000000)

        forecast.append({

            "week": i,
            "predicted_sales": prediction
        })

    return forecast