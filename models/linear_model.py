import os
import joblib
import numpy as np

from sklearn.linear_model import LinearRegression

from utils.evaluation import (
    evaluate_model,
    save_metrics
)


# ==========================================
# Build Model
# ==========================================

def build_model():

    return LinearRegression()


# ==========================================
# Train
# ==========================================

def train_model(
    X_train,
    y_train,
    X_test,
    y_test
):

    # Convert 3D sequence data to 2D
    X_train = X_train.reshape(
        X_train.shape[0],
        X_train.shape[1] * X_train.shape[2]
    )

    X_test = X_test.reshape(
        X_test.shape[0],
        X_test.shape[1] * X_test.shape[2]
    )

    print("Linear X_train shape:", X_train.shape)
    print("Linear X_test shape :", X_test.shape)

    model = LinearRegression()

    model.fit(
        X_train,
        y_train.ravel()
    )

    predictions = model.predict(X_test)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        model,
        "models/linear.pkl"
    )

    metrics = evaluate_model(
        "Linear Regression",
        y_test,
        predictions
    )

    save_metrics(
        metrics,
        "reports/linear_metrics.json"
    )

    return model, predictions, metrics


# ==========================================
# Predict
# ==========================================

def predict(

    model,

    X

):

    X = X.reshape(

        X.shape[0],

        -1

    )

    return model.predict(X)


# ==========================================
# Summary
# ==========================================

def print_summary(metrics):

    print()

    print("=" * 60)

    print("LINEAR REGRESSION")

    print("=" * 60)

    print(

        f"MAE   : {metrics['MAE']}"

    )

    print(

        f"RMSE  : {metrics['RMSE']}"

    )

    print(

        f"MAPE  : {metrics['MAPE']}"

    )

    print(

        f"R2    : {metrics['R2']}"

    )

    print("=" * 60)