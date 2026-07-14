import numpy as np
import pandas as pd


# ==========================================
# Latest Technical Indicators
# ==========================================

def latest_indicators(df):

    latest = df.iloc[-1]

    return {

        "Close": round(float(latest["Close"]), 2),

        "RSI": round(float(latest["RSI"]), 2),

        "MACD": round(float(latest["MACD"]), 2),

        "MACD_SIGNAL": round(float(latest["MACD_SIGNAL"]), 2),

        "MACD_DIFF": round(float(latest["MACD_DIFF"]), 2),

        "SMA20": round(float(latest["SMA20"]), 2),

        "SMA50": round(float(latest["SMA50"]), 2),

        "EMA20": round(float(latest["EMA20"]), 2),

        "EMA50": round(float(latest["EMA50"]), 2),

        "ADX": round(float(latest["ADX"]), 2),

        "ATR": round(float(latest["ATR"]), 2),

        "CCI": round(float(latest["CCI"]), 2),

        "WILLIAMS_R": round(float(latest["WILLIAMS_R"]), 2),

        "STOCH": round(float(latest["STOCH"]), 2),

        "STOCH_SIGNAL": round(float(latest["STOCH_SIGNAL"]), 2),

        "BB_UPPER": round(float(latest["BB_UPPER"]), 2),

        "BB_LOWER": round(float(latest["BB_LOWER"]), 2),

        "BB_MIDDLE": round(float(latest["BB_MIDDLE"]), 2),

        "VOLATILITY": round(float(latest["VOLATILITY"]), 4)

    }


# ==========================================
# Support & Resistance
# ==========================================

def support_resistance(df, period=20):

    recent = df.tail(period)

    support = recent["Low"].min()

    resistance = recent["High"].max()

    return {

        "support": round(float(support), 2),

        "resistance": round(float(resistance), 2)

    }


# ==========================================
# Trend
# ==========================================

def trend_analysis(indicators):

    if indicators["EMA20"] > indicators["EMA50"]:

        trend = "Bullish"

    elif indicators["EMA20"] < indicators["EMA50"]:

        trend = "Bearish"

    else:

        trend = "Sideways"

    return trend


# ==========================================
# Risk Level
# ==========================================

def risk_level(indicators):

    rsi = indicators["RSI"]

    adx = indicators["ADX"]

    volatility = indicators["VOLATILITY"]

    score = 0

    if rsi > 70 or rsi < 30:

        score += 1

    if adx > 30:

        score += 1

    if volatility > 0.03:

        score += 1

    if score == 0:

        return "Low"

    elif score == 1:

        return "Moderate"

    elif score == 2:

        return "High"

    else:

        return "Very High"


# ==========================================
# Overall Market Analysis
# ==========================================

def analyze_market(df):

    indicators = latest_indicators(df)

    sr = support_resistance(df)

    trend = trend_analysis(indicators)

    risk = risk_level(indicators)

    analysis = {

        "Close": indicators["Close"],

        "RSI": indicators["RSI"],

        "MACD": indicators["MACD"],

        "MACD_SIGNAL": indicators["MACD_SIGNAL"],

        "EMA20": indicators["EMA20"],

        "EMA50": indicators["EMA50"],

        "SMA20": indicators["SMA20"],

        "SMA50": indicators["SMA50"],

        "ADX": indicators["ADX"],

        "ATR": indicators["ATR"],

        "CCI": indicators["CCI"],

        "WILLIAMS_R": indicators["WILLIAMS_R"],

        "STOCH": indicators["STOCH"],

        "BB_UPPER": indicators["BB_UPPER"],

        "BB_LOWER": indicators["BB_LOWER"],

        "support": sr["support"],

        "resistance": sr["resistance"],

        "trend": trend,

        "risk": risk

    }

    return analysis