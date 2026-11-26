"""Train the plant disease classifier.

Usage:
    python -m src.train                 # MobileNetV2 transfer learning (recommended)
    python -m src.train --model baseline --epochs 15
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from . import config
from .data import load_datasets
from .model import build_baseline_cnn, build_transfer_model


def callbacks(patience=3):
    config.MODEL_DIR.mkdir(exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            config.MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def plot_history(histories, path):
    acc = sum((h.history["accuracy"] for h in histories), [])
    val_acc = sum((h.history["val_accuracy"] for h in histories), [])
    loss = sum((h.history["loss"] for h in histories), [])
    val_loss = sum((h.history["val_loss"] for h in histories), [])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(acc, label="train")
    axes[0].plot(val_acc, label="validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(loss, label="train")
    axes[1].plot(val_loss, label="validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["transfer", "baseline"], default="transfer")
    parser.add_argument("--epochs", type=int, default=None, help="epochs for the baseline model")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(config.SEED)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    train_ds, val_ds, _, class_names = load_datasets()
    print(f"{len(class_names)} classes found")

    histories = []
    if args.model == "baseline":
        model = build_baseline_cnn(len(class_names))
        compile_model(model, config.LR_HEAD)
        model.summary()
        histories.append(
            model.fit(train_ds, validation_data=val_ds,
                      epochs=args.epochs or 15, callbacks=callbacks())
        )
    else:
        model, base = build_transfer_model(len(class_names))

        # Phase 1: train only the new head
        compile_model(model, config.LR_HEAD)
        model.summary()
        histories.append(
            model.fit(train_ds, validation_data=val_ds,
                      epochs=config.EPOCHS_HEAD, callbacks=callbacks())
        )

        # Phase 2: fine-tune the top layers of MobileNetV2 with a small learning rate
        base.trainable = True
        for layer in base.layers[:-config.FINE_TUNE_LAYERS]:
            layer.trainable = False
        compile_model(model, config.LR_FINE_TUNE)  # must recompile after changing trainable
        histories.append(
            model.fit(train_ds, validation_data=val_ds,
                      epochs=config.EPOCHS_FINE_TUNE, callbacks=callbacks())
        )

    plot_history(histories, config.RESULTS_DIR / "training_curves.png")
    print(f"Best model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
