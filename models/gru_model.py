import os
import json
import time

import matplotlib.pyplot as plt

from keras.models import Sequential

from keras.layers import (
    Input,
    GRU,
    Dense,
    Dropout
)

from keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from keras.optimizers import Adam

from utils.evaluation import (
    evaluate_model,
    save_metrics
)


# ==========================================
# Build GRU Model
# ==========================================

def build_model(input_shape):

    model = Sequential([

        Input(shape=input_shape),

        GRU(
            128,
            return_sequences=True
        ),

        Dropout(0.2),

        GRU(
            64
        ),

        Dropout(0.2),

        Dense(
            32,
            activation="relu"
        ),

        Dense(
            16,
            activation="relu"
        ),

        Dense(1)

    ])

    model.compile(

        optimizer=Adam(
            learning_rate=0.001
        ),

        loss="mean_squared_error"

    )

    return model


# ==========================================
# Callbacks
# ==========================================

def create_callbacks():

    os.makedirs(
        "models",
        exist_ok=True
    )

    callbacks = [

        EarlyStopping(

            monitor="val_loss",

            patience=5,

            restore_best_weights=True

        ),

        ModelCheckpoint(

            filepath="models/gru.keras",

            monitor="val_loss",

            save_best_only=True,

            verbose=1

        ),

        ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.5,

            patience=3,

            verbose=1

        )

    ]

    return callbacks


# ==========================================
# Train
# ==========================================

def train_model(

    X_train,

    y_train,

    X_test,

    y_test,

    epochs=30,

    batch_size=32

):

    model = build_model(

        (

            X_train.shape[1],

            X_train.shape[2]

        )

    )

    callbacks = create_callbacks()

    start = time.time()

    history = model.fit(

        X_train,

        y_train,

        validation_data=(

            X_test,

            y_test

        ),

        epochs=epochs,

        batch_size=batch_size,

        callbacks=callbacks,

        verbose=1

    )

    training_time = round(

        time.time() - start,

        2

    )

    predictions = model.predict(

        X_test,

        verbose=0

    )

    metrics = evaluate_model(

        "GRU",

        y_test,

        predictions

    )

    save_metrics(

        metrics,

        "reports/gru_metrics.json"

    )

    metadata = {

        "Model": "GRU",

        "Epochs": epochs,

        "Batch Size": batch_size,

        "Training Time (sec)": training_time,

        "Input Shape": list(

            X_train.shape

        )

    }

    with open(

        "reports/gru_info.json",

        "w"

    ) as f:

        json.dump(

            metadata,

            f,

            indent=4

        )

    return (

        model,

        history,

        metrics

    )


# ==========================================
# Plot Loss
# ==========================================

def plot_loss(history):

    plt.figure(

        figsize=(10,5)

    )

    plt.plot(

        history.history["loss"],

        label="Training Loss"

    )

    plt.plot(

        history.history["val_loss"],

        label="Validation Loss"

    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("GRU Training")

    plt.grid(True)

    plt.legend()

    os.makedirs(

        "reports",

        exist_ok=True

    )

    plt.savefig(

        "reports/gru_loss.png"

    )

    plt.close()


# ==========================================
# Predict
# ==========================================

def predict(

    model,

    X

):

    return model.predict(

        X,

        verbose=0

    )


# ==========================================
# Summary
# ==========================================

def print_summary(metrics):

    print()

    print("=" * 60)

    print("GRU RESULTS")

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