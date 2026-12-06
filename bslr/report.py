from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def summarise(y_true, y_pred, labels=config.LABELS):
    print(f"Accuracy: {np.mean(y_true == y_pred):.1%} on {len(y_true)} clips\n")
    print(classification_report(y_true, y_pred, labels=range(len(labels)),
                                target_names=labels, zero_division=0))


def save_confusion(matrix, path, title, labels=config.LABELS):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(cmap="Blues", xticks_rotation=45)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def confusion(y_true, y_pred, labels=config.LABELS):
    return confusion_matrix(y_true, y_pred, labels=range(len(labels)))


def save_history(history, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(history.history["accuracy"], label="training")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
