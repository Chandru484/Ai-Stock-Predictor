import os
import json
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


# ==========================================
# Evaluate Model
# ==========================================

def evaluate_model(
    model_name,
    y_true,
    y_pred
):
    """
    Evaluate regression model.
    """

    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    mape = mean_absolute_percentage_error(
        y_true,
        y_pred
    ) * 100

    r2 = r2_score(
        y_true,
        y_pred
    )

    metrics = {

        "Model": model_name,

        "MAE": round(float(mae), 4),

        "RMSE": round(float(rmse), 4),

        "MAPE": round(float(mape), 2),

        "R2": round(float(r2), 4)

    }

    return metrics


# ==========================================
# Save Metrics
# ==========================================

def save_metrics(
    metrics,
    filename
):

    os.makedirs(
        "reports",
        exist_ok=True
    )

    with open(
        filename,
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print(
        f"Saved -> {filename}"
    )


# ==========================================
# Load Metrics
# ==========================================

def load_metrics(
    filename
):

    if not os.path.exists(
        filename
    ):
        return None

    with open(
        filename,
        "r"
    ) as f:

        return json.load(f)


# ==========================================
# Compare Models
# ==========================================

def compare_models(
    metrics_list
):
    """
    Sort models by RMSE (lower is better)
    """

    metrics_list = sorted(

        metrics_list,

        key=lambda x: x["RMSE"]

    )

    return metrics_list


# ==========================================
# Save Comparison Report
# ==========================================

def save_comparison(
    metrics_list
):

    comparison = {}

    for metric in metrics_list:

        comparison[
            metric["Model"]
        ] = {

            "MAE": metric["MAE"],

            "RMSE": metric["RMSE"],

            "MAPE": metric["MAPE"],

            "R2": metric["R2"]

        }

    with open(

        "reports/model_comparison.json",

        "w"

    ) as f:

        json.dump(

            comparison,

            f,

            indent=4

        )

    print(
        "Saved -> reports/model_comparison.json"
    )


# ==========================================
# Print Comparison Table
# ==========================================

def print_comparison(
    metrics_list
):

    print("\n")

    print("=" * 70)

    print("MODEL COMPARISON")

    print("=" * 70)

    print(
        f"{'Model':25}"
        f"{'MAE':>10}"
        f"{'RMSE':>10}"
        f"{'MAPE':>10}"
        f"{'R2':>10}"
    )

    print("-" * 70)

    for metric in metrics_list:

        print(

            f"{metric['Model']:25}"

            f"{metric['MAE']:>10}"

            f"{metric['RMSE']:>10}"

            f"{metric['MAPE']:>10}"

            f"{metric['R2']:>10}"

        )

    print("=" * 70)