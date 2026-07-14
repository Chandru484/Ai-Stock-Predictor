import os
import json
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from keras.models import load_model

from utils.indicators import add_indicators
from utils.forecasting import (
    forecast_days,
    forecast_summary
)

from utils.analysis import analyze_market
from utils.recommendation import dashboard_recommendation

# ==========================================
# Configuration
# ==========================================

LOOKBACK = 60

# ==========================================
# Load Models
# ==========================================

MODELS = {}

if os.path.exists("models/model.keras"):
    MODELS["LSTM"] = load_model("models/model.keras")

if os.path.exists("models/gru.keras"):
    MODELS["GRU"] = load_model("models/gru.keras")

if os.path.exists("models/linear.pkl"):
    MODELS["Linear Regression"] = joblib.load(
        "models/linear.pkl"
    )

if os.path.exists("models/random_forest.pkl"):
    MODELS["Random Forest"] = joblib.load(
        "models/random_forest.pkl"
    )

if os.path.exists("models/xgboost.pkl"):
    MODELS["XGBoost"] = joblib.load(
        "models/xgboost.pkl"
    )

# ==========================================
# Load Scalers
# ==========================================

feature_scaler = joblib.load(
    "models/feature_scaler.pkl"
)

target_scaler = joblib.load(
    "models/target_scaler.pkl"
)

# ==========================================
# Load Best Model
# ==========================================

with open(
    "reports/best_model.json",
    "r"
) as f:

    BEST_MODEL = json.load(f)["Model"]


# ==========================================
# Download Data
# ==========================================

def load_stock(symbol):

    df = yf.download(

        symbol,

        period="5y",

        auto_adjust=True,

        progress=False

    )

    if isinstance(df.columns, pd.MultiIndex):

        df.columns = df.columns.get_level_values(0)

    df = df[
        [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    ]

    df = add_indicators(df)

    return df


# ==========================================
# Prediction
# ==========================================

def predict(symbol="AAPL"):

    df = load_stock(symbol)

    current_price = float(
        df["Close"].iloc[-1]
    )

    scaled = feature_scaler.transform(df)

    model = MODELS[BEST_MODEL]

    if BEST_MODEL in [

        "LSTM",

        "GRU"

    ]:

        forecast = forecast_days(

            model,

            feature_scaler,

            target_scaler,

            scaled,

            days=7

        )

    else:

        X = scaled[-LOOKBACK:]

        X = X.reshape(1, -1)

        prediction = model.predict(X)[0]

        prediction = target_scaler.inverse_transform(
            [[prediction]]
        )[0][0]

        forecast = [

            round(float(prediction),2)

            for _ in range(7)

        ]

    summary = forecast_summary(

        current_price,

        forecast

    )

    analysis = analyze_market(df)

    recommendation = dashboard_recommendation(

        analysis,

        summary

    )

    return {

        "symbol": symbol,

        "best_model": BEST_MODEL,

        "current_price": round(current_price,2),

        "forecast": forecast,

        "summary": summary,

        "analysis": analysis,

        "recommendation": recommendation

    }


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":

    result = predict("AAPL")

    print(json.dumps(
        result,
        indent=4
    ))