import os
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler

from utils.indicators import add_indicators

LOOKBACK = 60


# ==========================================
# Download Stock Data
# ==========================================

def download_stock_data(
    symbol="AAPL",
    start="2015-01-01",
    end=None
):

    print(f"Downloading {symbol} data...")

    df = yf.download(
        symbol,
        start=start,
        end=end,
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

    df.dropna(inplace=True)

    os.makedirs("data", exist_ok=True)

    df.to_csv(
        "data/stock_data.csv",
        index=True
    )

    print("Stock data saved.")

    return df


# ==========================================
# Feature Engineering
# ==========================================

def prepare_dataset(df):

    df = add_indicators(df)

    return df


# ==========================================
# Create Dataset
# ==========================================

def create_dataset(df):

    feature_columns = list(df.columns)

    feature_scaler = MinMaxScaler()

    feature_data = feature_scaler.fit_transform(df)

    target_scaler = MinMaxScaler()

    target_data = target_scaler.fit_transform(
        df[
            ["Close"]
        ]
    )

    os.makedirs(
        "models",
        exist_ok=True
    )

    joblib.dump(
        feature_scaler,
        "models/feature_scaler.pkl"
    )

    joblib.dump(
        target_scaler,
        "models/target_scaler.pkl"
    )

    X = []

    y = []

    for i in range(
        LOOKBACK,
        len(df) - 1
    ):

        X.append(
            feature_data[
                i - LOOKBACK:i
            ]
        )

        y.append(
            target_data[
                i + 1
            ]
        )

    X = np.array(X)

    y = np.array(y)

    print("\nDataset Shape")

    print(f"X : {X.shape}")

    print(f"y : {y.shape}")

    return (
        X,
        y,
        feature_scaler,
        target_scaler,
        feature_columns
    )


# ==========================================
# Train/Test Split
# ==========================================

def split_dataset(
    X,
    y,
    train_ratio=0.8
):

    train_size = int(
        len(X) * train_ratio
    )

    X_train = X[:train_size]

    X_test = X[train_size:]

    y_train = y[:train_size]

    y_test = y[train_size:]

    return (

        X_train,

        X_test,

        y_train,

        y_test

    )


# ==========================================
# Load Everything
# ==========================================

def load_and_prepare_data(
    symbol="AAPL"
):

    df = download_stock_data(
        symbol
    )

    df = prepare_dataset(
        df
    )

    (
        X,
        y,
        feature_scaler,
        target_scaler,
        feature_columns
    ) = create_dataset(
        df
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_dataset(
        X,
        y
    )

    print("\nFeature Columns")

    print("-" * 40)

    for feature in feature_columns:

        print(feature)

    return (

        X_train,

        X_test,

        y_train,

        y_test,

        feature_scaler,

        target_scaler,

        df

    )