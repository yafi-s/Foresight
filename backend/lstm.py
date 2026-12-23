"""One small LSTM. Training is seeded and uses deterministic ops."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

THREADS = 2
try:
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass  # TensorFlow was already initialised by the host process.


def build(window, features, protocol):
    model = keras.Sequential([
        keras.Input((window, features)),
        keras.layers.LSTM(protocol.lstm_units),
        keras.layers.Dropout(protocol.lstm_dropout),
        keras.layers.Dense(protocol.horizons),
    ])
    model.compile(optimizer=keras.optimizers.Adam(protocol.lstm_learning_rate, clipnorm=1.0), loss="huber")
    return model


def train(x, y, x_val, y_val, *, protocol, seed):
    """Fit with early stopping on validation loss. Return (model, epochs run)."""
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = build(x.shape[1], x.shape[2], protocol)
    stop = keras.callbacks.EarlyStopping(patience=protocol.lstm_patience, restore_best_weights=True)
    history = model.fit(x, y, validation_data=(x_val, y_val), epochs=protocol.lstm_epochs,
                        batch_size=protocol.lstm_batch, callbacks=[stop], verbose=0)
    return model, len(history.history["loss"])


def save(model, path):
    model.save(path)


def load(path):
    # safe_mode (the default) refuses serialised Python code; only stock layers are used.
    return keras.models.load_model(path, compile=False)
