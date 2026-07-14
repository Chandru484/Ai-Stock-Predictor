import os
import json

from utils.preprocessing import load_and_prepare_data

from utils.evaluation import (
    compare_models,
    save_comparison,
    print_comparison
)

# ==============================
# Models
# ==============================

from models.lstm_model import (
    train_model as train_lstm,
    plot_loss as plot_lstm_loss,
    print_summary as lstm_summary
)

from models.gru_model import (
    train_model as train_gru,
    plot_loss as plot_gru_loss,
    print_summary as gru_summary
)

from models.linear_model import (
    train_model as train_linear,
    print_summary as linear_summary
)

from models.random_forest_model import (
    train_model as train_random_forest,
    print_summary as rf_summary
)

from models.xgboost_model import (
    train_model as train_xgboost,
    print_summary as xgb_summary
)

# ==============================
# Configuration
# ==============================

STOCK_SYMBOL = "AAPL"

EPOCHS = 30

BATCH_SIZE = 32

os.makedirs("models", exist_ok=True)

os.makedirs("reports", exist_ok=True)

# ==============================
# Metadata
# ==============================

def save_training_metadata(df):

    metadata = {

        "Stock": STOCK_SYMBOL,

        "Rows": len(df),

        "Columns": len(df.columns),

        "Features": list(df.columns),

        "Lookback": 60,

        "Epochs": EPOCHS,

        "Batch Size": BATCH_SIZE

    }

    with open(

        "reports/model_info.json",

        "w"

    ) as f:

        json.dump(

            metadata,

            f,

            indent=4

        )

    print("Saved -> reports/model_info.json")

# ==============================
# Load Dataset
# ==============================

print("=" * 70)

print("AI STOCK PRICE PREDICTOR")

print("=" * 70)

X_train,\
X_test,\
y_train,\
y_test,\
feature_scaler,\
target_scaler,\
df = load_and_prepare_data(

    STOCK_SYMBOL

)

save_training_metadata(df)

metrics_list = []

# ==============================
# LSTM
# ==============================

print("\n")

print("=" * 70)

print("Training LSTM")

print("=" * 70)

lstm_model,\
lstm_history,\
lstm_metrics = train_lstm(

    X_train,

    y_train,

    X_test,

    y_test,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE

)

plot_lstm_loss(

    lstm_history

)

lstm_summary(

    lstm_metrics

)

metrics_list.append(

    lstm_metrics

)

# ==============================
# GRU
# ==============================

print("\n")

print("=" * 70)

print("Training GRU")

print("=" * 70)

gru_model,\
gru_history,\
gru_metrics = train_gru(

    X_train,

    y_train,

    X_test,

    y_test,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE

)

plot_gru_loss(

    gru_history

)

gru_summary(

    gru_metrics

)

metrics_list.append(

    gru_metrics

)

# ==============================
# Linear Regression
# ==============================

print("\n")

print("=" * 70)

print("Training Linear Regression")

print("=" * 70)

linear_model, \
linear_predictions, \
linear_metrics = train_linear(

    X_train,

    y_train,

    X_test,

    y_test

)

linear_summary(

    linear_metrics

)

metrics_list.append(

    linear_metrics

)

# ==============================
# Random Forest
# ==============================

print("\n")

print("=" * 70)

print("Training Random Forest")

print("=" * 70)

rf_model, \
rf_predictions, \
rf_metrics = train_random_forest(

    X_train,

    y_train,

    X_test,

    y_test

)

rf_summary(

    rf_metrics

)

metrics_list.append(

    rf_metrics

)

# ==============================
# XGBoost
# ==============================

print("\n")

print("=" * 70)

print("Training XGBoost")

print("=" * 70)

xgb_model, \
xgb_predictions, \
xgb_metrics = train_xgboost(

    X_train,

    y_train,

    X_test,

    y_test

)

xgb_summary(

    xgb_metrics

)

metrics_list.append(

    xgb_metrics
)

# ==============================
# Compare Models
# ==============================

print("\n")

print("=" * 70)

print("Comparing Models")

print("=" * 70)

metrics_list = compare_models(

    metrics_list

)

print_comparison(

    metrics_list

)

save_comparison(

    metrics_list

)

# ==========================================
# Best Model Selection
# ==========================================

best_model = metrics_list[0]

print("\n")

print("=" * 70)

print("BEST MODEL")

print("=" * 70)

print(f"Model : {best_model['Model']}")

print(f"MAE   : {best_model['MAE']}")

print(f"RMSE  : {best_model['RMSE']}")

print(f"MAPE  : {best_model['MAPE']}")

print(f"R2    : {best_model['R2']}")

with open(

    "reports/best_model.json",

    "w"

) as f:

    json.dump(

        best_model,

        f,

        indent=4

    )

print("\nSaved -> reports/best_model.json")


# ==========================================
# Training Summary
# ==========================================

print("\n")

print("=" * 70)

print("TRAINING SUMMARY")

print("=" * 70)

print(f"Stock Symbol      : {STOCK_SYMBOL}")

print(f"Training Samples  : {len(X_train)}")

print(f"Testing Samples   : {len(X_test)}")

print(f"Features          : {X_train.shape[2]}")

print(f"Lookback Window   : {X_train.shape[1]}")

print(f"Models Trained    : {len(metrics_list)}")

print(f"Best Model        : {best_model['Model']}")

print("=" * 70)

print("\nTraining Completed Successfully!")

print("=" * 70)


# ==========================================
# Main
# ==========================================

def main():

    """
    Entry point.
    Training starts automatically because the
    training pipeline executes above.
    """
    pass


if __name__ == "__main__":

    main()