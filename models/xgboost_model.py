import os
import json
import joblib
import numpy as np

from xgboost import XGBRegressor

from utils.evaluation import (
    evaluate_model,
    save_metrics
)


# ==========================================
# Build Model
# ==========================================

def build_model():

    model = XGBRegressor(

        objective="reg:squarederror",

        n_estimators=500,

        learning_rate=0.05,

        max_depth=6,

        subsample=0.8,

        colsample_bytree=0.8,

        random_state=42,

        n_jobs=-1

    )

    return model


# ==========================================
# Prepare Data
# ==========================================

def prepare_data(
    X_train,
    X_test
):

    X_train = X_train.reshape(

        X_train.shape[0],

        -1

    )

    X_test = X_test.reshape(

        X_test.shape[0],

        -1

    )

    return (

        X_train,

        X_test

    )


# ==========================================
# Train Model
# ==========================================

def train_model(

    X_train,

    y_train,

    X_test,

    y_test

):

    X_train, X_test = prepare_data(

        X_train,

        X_test

    )

    model = build_model()

    model.fit(

        X_train,

        y_train.ravel(),

        verbose=False

    )

    predictions = model.predict(

        X_test

    )

    os.makedirs(

        "models",

        exist_ok=True

    )

    joblib.dump(

        model,

        "models/xgboost.pkl"

    )

    metrics = evaluate_model(

        "XGBoost",

        y_test,

        predictions

    )

    save_metrics(

        metrics,

        "reports/xgboost_metrics.json"

    )

    save_feature_importance(

        model

    )

    return (

        model,

        predictions,

        metrics

    )


# ==========================================
# Save Feature Importance
# ==========================================

def save_feature_importance(
    model
):

    importance = model.feature_importances_

    np.save(

        "reports/xgboost_importance.npy",

        importance

    )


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

    print("XGBOOST")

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