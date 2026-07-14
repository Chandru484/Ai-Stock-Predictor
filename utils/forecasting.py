import numpy as np


# ==========================================
# Single Day Prediction
# ==========================================

def predict_next_day(
    model,
    feature_scaler,
    target_scaler,
    scaled_data
):
    """
    Predict next day's closing price.
    """

    sequence = scaled_data[-60:]

    sequence = np.array(sequence)

    sequence = sequence.reshape(
        1,
        sequence.shape[0],
        sequence.shape[1]
    )

    prediction = model.predict(
        sequence,
        verbose=0
    )

    prediction = target_scaler.inverse_transform(
        prediction
    )

    return float(
        prediction[0][0]
    )


# ==========================================
# Recursive Forecast
# ==========================================

def forecast_days(
    model,
    feature_scaler,
    target_scaler,
    scaled_data,
    days=7
):
    """
    Forecast multiple future days.

    Returns
    -------
    list
        Predicted closing prices
    """

    future = []

    current_sequence = scaled_data.copy()

    close_index = 3

    for _ in range(days):

        window = current_sequence[-60:]

        X = np.array(window)

        X = X.reshape(
            1,
            X.shape[0],
            X.shape[1]
        )

        prediction = model.predict(
            X,
            verbose=0
        )

        predicted_close = target_scaler.inverse_transform(
            prediction
        )[0][0]

        future.append(
            round(
                float(predicted_close),
                2
            )
        )

        next_row = current_sequence[-1].copy()

        scaled_close = target_scaler.transform(
            [[predicted_close]]
        )[0][0]

        next_row[close_index] = scaled_close

        current_sequence = np.vstack(
            [
                current_sequence,
                next_row
            ]
        )

    return future


# ==========================================
# Trend Detection
# ==========================================

def detect_trend(
    current_price,
    predicted_price
):

    difference = predicted_price - current_price

    percentage = (
        difference / current_price
    ) * 100

    if percentage >= 3:

        trend = "Strong Bullish"

    elif percentage >= 1:

        trend = "Bullish"

    elif percentage <= -3:

        trend = "Strong Bearish"

    elif percentage <= -1:

        trend = "Bearish"

    else:

        trend = "Sideways"

    return {

        "trend": trend,

        "difference": round(
            difference,
            2
        ),

        "percentage": round(
            percentage,
            2
        )

    }


# ==========================================
# Confidence Score
# ==========================================

def confidence_score(
    current_price,
    forecast_prices
):
    """
    Simple confidence estimate
    based on prediction stability.
    """

    forecast = np.array(
        forecast_prices
    )

    std = np.std(
        forecast
    )

    volatility = (
        std / current_price
    ) * 100

    confidence = max(

        50,

        100 - volatility * 8

    )

    confidence = min(
        confidence,
        99
    )

    return round(
        confidence,
        2
    )


# ==========================================
# Forecast Summary
# ==========================================

def forecast_summary(
    current_price,
    forecast_prices
):

    trend = detect_trend(
        current_price,
        forecast_prices[-1]
    )

    confidence = confidence_score(
        current_price,
        forecast_prices
    )

    return {

        "current_price": round(
            current_price,
            2
        ),

        "last_prediction": round(
            forecast_prices[-1],
            2
        ),

        "trend": trend["trend"],

        "difference": trend["difference"],

        "percentage": trend["percentage"],

        "confidence": confidence

    }