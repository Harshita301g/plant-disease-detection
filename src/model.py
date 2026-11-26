import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

from . import config


def _augmentation():
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )


def build_transfer_model(num_classes):
    """MobileNetV2 (ImageNet weights) + new classifier head.

    Input: raw RGB pixels in [0, 255]. Rescaling is done inside the model,
    so prediction code does not need any preprocessing.
    """
    inputs = layers.Input(shape=(*config.IMG_SIZE, 3))
    x = _augmentation()(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)  # MobileNetV2 expects [-1, 1]

    base = MobileNetV2(include_top=False, weights="imagenet", input_shape=(*config.IMG_SIZE, 3))
    base.trainable = False
    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="plant_disease_mobilenetv2"), base


def build_baseline_cnn(num_classes):
    """Simple CNN trained from scratch, used as a baseline for comparison."""
    inputs = layers.Input(shape=(*config.IMG_SIZE, 3))
    x = _augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="plant_disease_baseline_cnn")
