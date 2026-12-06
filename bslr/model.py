from pathlib import Path

import numpy as np
import tensorflow as tf

import config
from bslr import features
from bslr.dataset import Standardiser

MODEL_FILE = "bsl_sign_model.keras"
PREPROCESS_FILE = "bsl_preprocess.npz"


def build_model(n_features, n_classes=len(config.LABELS), seq_len=config.SEQ_LEN):
    model = tf.keras.Sequential([
        tf.keras.layers.Input((seq_len, n_features)),
        tf.keras.layers.GaussianNoise(0.1),
        tf.keras.layers.Bidirectional(tf.keras.layers.GRU(64, return_sequences=True)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Bidirectional(tf.keras.layers.GRU(64)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train(X_train, y_train, X_val, y_val, verbose=2):
    scale = Standardiser().fit(X_train)
    model = build_model(X_train.shape[-1])
    history = model.fit(
        scale(X_train), y_train,
        validation_data=(scale(X_val), y_val),
        epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, verbose=verbose,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=config.PATIENCE, restore_best_weights=True)],
    )
    return model, scale, history


def save(model, scale, folder=config.MODEL_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / MODEL_FILE)
    np.savez(folder / PREPROCESS_FILE, mean=scale.mean, std=scale.std,
             labels=np.array(config.LABELS), seq_len=config.SEQ_LEN)


def load(folder=None):
    # your own model if you have trained one, otherwise the included pretrained model
    if folder is None:
        folder = config.MODEL_DIR if (config.MODEL_DIR / MODEL_FILE).exists() else config.PRETRAINED_DIR
    folder = Path(folder)
    print(f"Loading model from {folder}")
    model = tf.keras.models.load_model(folder / MODEL_FILE)
    pre = np.load(folder / PREPROCESS_FILE)
    n_expected, n_now = len(pre["mean"]), len(features.feature_names())
    if n_expected != n_now:
        raise SystemExit(f"Model expects {n_expected} features but the current settings "
                         f"produce {n_now}. Retrain with scripts.train.")
    return model, Standardiser(pre["mean"], pre["std"]), [str(l) for l in pre["labels"]]
