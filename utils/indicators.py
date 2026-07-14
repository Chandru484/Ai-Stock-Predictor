import pandas as pd

from ta.trend import (
    SMAIndicator,
    EMAIndicator,
    MACD,
    ADXIndicator,
    CCIIndicator
)

from ta.momentum import (
    RSIIndicator,
    StochasticOscillator,
    WilliamsRIndicator
)

from ta.volatility import (
    BollingerBands,
    AverageTrueRange
)

from ta.volume import (
    OnBalanceVolumeIndicator
)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to stock dataframe.
    """

    df = df.copy()

    # -----------------------------
    # Moving Averages
    # -----------------------------

    df["SMA20"] = SMAIndicator(
        close=df["Close"],
        window=20
    ).sma_indicator()

    df["SMA50"] = SMAIndicator(
        close=df["Close"],
        window=50
    ).sma_indicator()

    df["EMA20"] = EMAIndicator(
        close=df["Close"],
        window=20
    ).ema_indicator()

    df["EMA50"] = EMAIndicator(
        close=df["Close"],
        window=50
    ).ema_indicator()

    # -----------------------------
    # RSI
    # -----------------------------

    df["RSI"] = RSIIndicator(
        close=df["Close"],
        window=14
    ).rsi()

    # -----------------------------
    # MACD
    # -----------------------------

    macd = MACD(df["Close"])

    df["MACD"] = macd.macd()

    df["MACD_SIGNAL"] = macd.macd_signal()

    df["MACD_DIFF"] = macd.macd_diff()

    # -----------------------------
    # Bollinger Bands
    # -----------------------------

    bb = BollingerBands(df["Close"])

    df["BB_UPPER"] = bb.bollinger_hband()

    df["BB_LOWER"] = bb.bollinger_lband()

    df["BB_MIDDLE"] = bb.bollinger_mavg()

    df["BB_WIDTH"] = bb.bollinger_wband()

    # -----------------------------
    # ATR
    # -----------------------------

    atr = AverageTrueRange(
        high=df["High"],
        low=df["Low"],
        close=df["Close"]
    )

    df["ATR"] = atr.average_true_range()

    # -----------------------------
    # ADX
    # -----------------------------

    adx = ADXIndicator(
        high=df["High"],
        low=df["Low"],
        close=df["Close"]
    )

    df["ADX"] = adx.adx()

    # -----------------------------
    # CCI
    # -----------------------------

    cci = CCIIndicator(
        high=df["High"],
        low=df["Low"],
        close=df["Close"]
    )

    df["CCI"] = cci.cci()

    # -----------------------------
    # Williams %R
    # -----------------------------

    williams = WilliamsRIndicator(
        high=df["High"],
        low=df["Low"],
        close=df["Close"]
    )

    df["WILLIAMS_R"] = williams.williams_r()

    # -----------------------------
    # Stochastic Oscillator
    # -----------------------------

    stoch = StochasticOscillator(
        high=df["High"],
        low=df["Low"],
        close=df["Close"]
    )

    df["STOCH"] = stoch.stoch()

    df["STOCH_SIGNAL"] = stoch.stoch_signal()

    # -----------------------------
    # On Balance Volume
    # -----------------------------

    obv = OnBalanceVolumeIndicator(
        close=df["Close"],
        volume=df["Volume"]
    )

    df["OBV"] = obv.on_balance_volume()

    # -----------------------------
    # Daily Return
    # -----------------------------

    df["RETURN"] = df["Close"].pct_change()

    # -----------------------------
    # Volatility
    # -----------------------------

    df["VOLATILITY"] = (
        df["Close"]
        .rolling(20)
        .std()
    )

    # -----------------------------
    # Remove NaN
    # -----------------------------

    df.dropna(inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df