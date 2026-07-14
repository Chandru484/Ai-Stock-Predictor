"""
AI Recommendation Engine

This module generates BUY / HOLD / SELL recommendations
based on technical indicators and model forecast.
"""

import pandas as pd


# ==========================================
# Recommendation Engine
# ==========================================

def generate_recommendation(
    indicators: dict,
    forecast: dict
):

    score = 0

    reasons = []

    # ----------------------------------
    # RSI
    # ----------------------------------

    rsi = indicators["RSI"]

    if rsi < 30:

        score += 2

        reasons.append(
            "RSI indicates oversold market."
        )

    elif rsi > 70:

        score -= 2

        reasons.append(
            "RSI indicates overbought market."
        )

    else:

        score += 1

        reasons.append(
            "RSI is in a healthy range."
        )

    # ----------------------------------
    # MACD
    # ----------------------------------

    if indicators["MACD"] > indicators["MACD_SIGNAL"]:

        score += 2

        reasons.append(
            "MACD bullish crossover."
        )

    else:

        score -= 2

        reasons.append(
            "MACD bearish crossover."
        )

    # ----------------------------------
    # Moving Average
    # ----------------------------------

    if indicators["EMA20"] > indicators["EMA50"]:

        score += 2

        reasons.append(
            "EMA20 is above EMA50."
        )

    else:

        score -= 2

        reasons.append(
            "EMA20 is below EMA50."
        )

    # ----------------------------------
    # ADX
    # ----------------------------------

    if indicators["ADX"] > 25:

        score += 1

        reasons.append(
            "Strong trend detected."
        )

    else:

        reasons.append(
            "Weak trend."
        )

    # ----------------------------------
    # Bollinger Bands
    # ----------------------------------

    close = indicators["Close"]

    if close < indicators["BB_LOWER"]:

        score += 1

        reasons.append(
            "Price near lower Bollinger Band."
        )

    elif close > indicators["BB_UPPER"]:

        score -= 1

        reasons.append(
            "Price near upper Bollinger Band."
        )

    # ----------------------------------
    # Forecast Trend
    # ----------------------------------

    if forecast["trend"] in [

        "Bullish",

        "Strong Bullish"

    ]:

        score += 3

        reasons.append(
            "Model predicts upward movement."
        )

    elif forecast["trend"] in [

        "Bearish",

        "Strong Bearish"

    ]:

        score -= 3

        reasons.append(
            "Model predicts downward movement."
        )

    # ----------------------------------
    # Final Recommendation
    # ----------------------------------

    if score >= 6:

        recommendation = "BUY"

    elif score >= 2:

        recommendation = "HOLD"

    else:

        recommendation = "SELL"

    return {

        "recommendation": recommendation,

        "score": score,

        "confidence": forecast["confidence"],

        "reasons": reasons

    }


# ==========================================
# Recommendation Color
# ==========================================

def recommendation_color(
    recommendation
):

    colors = {

        "BUY": "#28a745",

        "HOLD": "#ffc107",

        "SELL": "#dc3545"

    }

    return colors.get(

        recommendation,

        "#6c757d"

    )


# ==========================================
# Dashboard Card
# ==========================================

def dashboard_recommendation(
    indicators,
    forecast
):

    result = generate_recommendation(

        indicators,

        forecast

    )

    result["color"] = recommendation_color(

        result["recommendation"]

    )

    return result