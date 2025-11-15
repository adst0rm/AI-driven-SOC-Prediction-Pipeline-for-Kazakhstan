from typing import Tuple, Optional, Dict, Any
import numpy as np


def build_mlp_regressor(
    input_dim: int,
    hidden_layers: Tuple[int, ...] = (256, 128),
    dropout_rate: float = 0.1,
    learning_rate: float = 1e-3,
) -> "tf.keras.Model":
    """Build a simple MLP regressor in Keras."""
    import tensorflow as tf  # local import to keep optional

    inputs = tf.keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for i, units in enumerate(hidden_layers):
        x = tf.keras.layers.Dense(units, activation="relu", name=f"dense_{i+1}")(x)
        if dropout_rate > 0:
            x = tf.keras.layers.Dropout(dropout_rate, name=f"dropout_{i+1}")(x)
    outputs = tf.keras.layers.Dense(1, name="target")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mlp_regressor")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


