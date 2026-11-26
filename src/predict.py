"""Predict the disease for a single leaf image.

Usage:  python -m src.predict path/to/leaf.jpg
"""
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

from . import config
from .data import load_class_names


def load_model():
    return tf.keras.models.load_model(config.MODEL_PATH)


def predict_image(model, image, class_names, top_k=3):
    """image: PIL.Image. Returns a list of (class_name, probability)."""
    image = image.convert("RGB").resize(config.IMG_SIZE)
    batch = np.expand_dims(np.array(image, dtype="float32"), axis=0)  # raw 0-255
    probs = model.predict(batch, verbose=0)[0]
    top = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in top]


def pretty(name):
    crop, _, disease = name.partition("___")
    return f"{crop.replace('_', ' ')} - {disease.replace('_', ' ')}"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.predict path/to/leaf.jpg")
    model = load_model()
    class_names = load_class_names()
    for name, p in predict_image(model, Image.open(sys.argv[1]), class_names):
        print(f"{p * 100:6.2f}%  {pretty(name)}")


if __name__ == "__main__":
    main()
