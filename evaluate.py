import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt

from keras.models import load_model

from utils.preprocessing import load_and_prepare_data
from utils.evaluation import (
    evaluate_model,
    compare_models,
    save_comparison,
    print_comparison
)

# ==============================
# Configuration
# ==============================

STOCK_SYMBOL = "AAPL"

os.makedirs("reports", exist_ok=True)

# ==============================
# Load Dataset
# ==============================

X_train, \
X_test, \
y_train, \
y_test, \
feature_scaler, \
target_scaler, \
df = load_and_prepare_data(STOCK_SYMBOL)

# ==============================
# Models
# ==============================

models = {}

if os.path.exists("models/model.keras"):

    models["LSTM"] = load_model(
        "models/model.keras"
    )

if os.path.exists("models/gru.keras"):

    models["GRU"] = load_model(
        "models/gru.keras"
    )

if os.path.exists("models/linear.pkl"):

    models["Linear Regression"] = joblib.load(
        "models/linear.pkl"
    )

if os.path.exists("models/random_forest.pkl"):

    models["Random Forest"] = joblib.load(
        "models/random_forest.pkl"
    )

if os.path.exists("models/xgboost.pkl"):

    models["XGBoost"] = joblib.load(
        "models/xgboost.pkl"
    )

# ==============================
# Evaluate
# ==============================

metrics_list = []

predictions_dict = {}

for name, model in models.items():

    if name in ["LSTM", "GRU"]:

        predictions = model.predict(
            X_test,
            verbose=0
        )

    else:

        X = X_test.reshape(
            X_test.shape[0],
            -1
        )

        predictions = model.predict(X)

    metrics = evaluate_model(

        name,

        y_test,

        predictions

    )

    metrics_list.append(metrics)

    predictions_dict[name] = predictions.flatten()

# ==============================
# Comparison
# ==============================

metrics_list = compare_models(
    metrics_list
)

print_comparison(
    metrics_list
)

save_comparison(
    metrics_list
)

# ==============================
# Best Model
# ==============================

best_model = metrics_list[0]

print("\n")

print("=" * 60)

print("BEST MODEL")

print("=" * 60)

print(best_model)

with open(

    "reports/best_model.json",

    "w"

) as f:

    json.dump(

        best_model,

        f,

        indent=4

    )

# ==============================
# Plot Comparison
# ==============================

names = [

    m["Model"]

    for m in metrics_list

]

rmse = [

    m["RMSE"]

    for m in metrics_list

]

plt.figure(figsize=(10,5))

plt.bar(

    names,

    rmse

)

plt.title("RMSE Comparison")

plt.ylabel("RMSE")

plt.grid(True)

plt.savefig(

    "reports/model_comparison.png"

)

plt.close()

# ==============================
# Prediction Plot
# ==============================

plt.figure(figsize=(14,6))

plt.plot(

    y_test,

    label="Actual"

)

for name in predictions_dict:

    plt.plot(

        predictions_dict[name],

        label=name

    )

plt.legend()

plt.grid(True)

plt.title("Model Predictions")

plt.savefig(

    "reports/predictions.png"

)

plt.close()

print("\n")

print("="*60)

print("Evaluation Completed Successfully!")

print("="*60)