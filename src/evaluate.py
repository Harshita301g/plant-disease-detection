"""Evaluate the trained model on the held-out test set.

Usage:  python -m src.evaluate
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from . import config
from .data import load_datasets


def main():
    _, _, test_ds, class_names = load_datasets()
    model = tf.keras.models.load_model(config.MODEL_PATH)

    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    accuracy = np.mean(np.array(y_true) == np.array(y_pred))
    print(f"Test accuracy: {accuracy:.4f}\n")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "classification_report.txt").write_text(
        f"Test accuracy: {accuracy:.4f}\n\n{report}"
    )

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "confusion_matrix.png", dpi=150)
    print(f"Saved report and confusion matrix to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
