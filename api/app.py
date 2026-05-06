from fastapi import FastAPI
from src.predict import predict_next_8_weeks

app = FastAPI()

@app.get("/")
def home():

    return {
        "message": "Sales Forecast API Running"
    }

@app.get("/forecast/{state}")
def forecast(state: str):

    predictions = predict_next_8_weeks(state)

    return {

        "state": state,
        "forecast": predictions
    }