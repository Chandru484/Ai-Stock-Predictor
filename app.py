from flask import (
    Flask,
    jsonify,
    render_template,
    request
)

from flask_cors import CORS

import json
import os

from predict import predict

app = Flask(__name__)

CORS(app)

# ==========================================
# Home
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ==========================================
# Prediction API
# ==========================================

@app.route("/predict")
def prediction():

    symbol = request.args.get(

        "symbol",

        "AAPL"

    ).upper()

    try:

        result = predict(symbol)

        return jsonify(result)

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500

# ==========================================
# Read JSON File
# ==========================================

def load_json(path):

    if not os.path.exists(path):

        return {}

    with open(

        path,

        "r"

    ) as f:

        return json.load(f)

# ==========================================
# Health Check
# ==========================================

@app.route("/health")
def health():

    return jsonify({

        "status": "Running",

        "service": "AI Stock Predictor",

        "version": "2.0"

    })

# ==========================================
# Available Models
# ==========================================

@app.route("/models")
def models():

    available = []

    files = {

        "LSTM": "models/model.keras",

        "GRU": "models/gru.keras",

        "Linear Regression": "models/linear.pkl",

        "Random Forest": "models/random_forest.pkl",

        "XGBoost": "models/xgboost.pkl"

    }

    for name, path in files.items():

        if os.path.exists(path):

            available.append(name)

    return jsonify({

        "models": available

    })

# ==========================================
# Best Model
# ==========================================

@app.route("/best-model")
def best_model():

    return jsonify(

        load_json(

            "reports/best_model.json"

        )

    )


import pandas as pd
import yfinance as yf

from utils.indicators import add_indicators


# ==========================================
# Historical Data
# ==========================================

@app.route("/history")
def history():

    symbol = request.args.get(

        "symbol",

        "AAPL"

    ).upper()

    try:

        df = yf.download(

            symbol,

            period="6mo",

            auto_adjust=True,

            progress=False

        )

        if isinstance(df.columns, pd.MultiIndex):

            df.columns = df.columns.get_level_values(0)

        history = []

        for date, row in df.iterrows():

            history.append({

                "date": str(date.date()),

                "price": round(

                    float(row["Close"]),

                    2

                )

            })

        return jsonify(history)

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500


# ==========================================
# Forecast API
# ==========================================

@app.route("/forecast")
def forecast():

    symbol = request.args.get(

        "symbol",

        "AAPL"

    ).upper()

    try:

        result = predict(symbol)

        return jsonify({

            "forecast": result["forecast"],

            "summary": result["summary"]

        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500


# ==========================================
# Technical Analysis
# ==========================================

@app.route("/analysis")
def analysis():

    symbol = request.args.get(

        "symbol",

        "AAPL"

    ).upper()

    try:

        result = predict(symbol)

        return jsonify(

            result["analysis"]

        )

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500


# ==========================================
# Recommendation
# ==========================================

@app.route("/recommendation")
def recommendation():

    symbol = request.args.get(

        "symbol",

        "AAPL"

    ).upper()

    try:

        result = predict(symbol)

        return jsonify(

            result["recommendation"]

        )

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500


# ==========================================
# Metrics
# ==========================================

@app.route("/metrics")
def metrics():

    try:

        comparison = load_json(

            "reports/model_comparison.json"

        )

        best = load_json(

            "reports/best_model.json"

        )

        return jsonify({

            "best_model": best,

            "comparison": comparison

        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500
    
# ==========================================
# Model Information
# ==========================================

@app.route("/model-info")
def model_info():

    try:

        info = load_json(
            "reports/model_info.json"
        )

        return jsonify(info)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# Model Comparison
# ==========================================

@app.route("/comparison")
def comparison():

    try:

        comparison = load_json(
            "reports/model_comparison.json"
        )

        return jsonify(comparison)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# Reports
# ==========================================

@app.route("/reports")
def reports():

    try:

        return jsonify({

            "best_model": load_json(
                "reports/best_model.json"
            ),

            "comparison": load_json(
                "reports/model_comparison.json"
            ),

            "lstm": load_json(
                "reports/lstm_metrics.json"
            ),

            "gru": load_json(
                "reports/gru_metrics.json"
            ),

            "linear": load_json(
                "reports/linear_metrics.json"
            ),

            "random_forest": load_json(
                "reports/random_forest_metrics.json"
            ),

            "xgboost": load_json(
                "reports/xgboost_metrics.json"
            )

        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500


# ==========================================
# Application Information
# ==========================================

@app.route("/about")
def about():

    return jsonify({

        "Project": "AI Stock Price Predictor",

        "Version": "2.0",

        "Framework": "Flask",

        "Deep Learning": "TensorFlow / Keras",

        "Machine Learning": [

            "Linear Regression",

            "Random Forest",

            "XGBoost",

            "LSTM",

            "GRU"

        ],

        "Forecast": "7 Days",

        "Author": "Chandru"

    })


# ==========================================
# Global Error Handler
# ==========================================

@app.errorhandler(404)
def not_found(error):

    return jsonify({

        "error": "Endpoint Not Found"

    }), 404


@app.errorhandler(500)
def internal_error(error):

    return jsonify({

        "error": "Internal Server Error"

    }), 500


# ==========================================
# Run Application
# ==========================================

if __name__ == "__main__":

    print("=" * 70)
    print("AI STOCK PRICE PREDICTOR")
    print("=" * 70)

    print("Server Running...")
    print("URL : http://127.0.0.1:5000")

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )

