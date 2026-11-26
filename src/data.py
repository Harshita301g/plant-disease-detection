import json

import tensorflow as tf

from . import config


def load_datasets():
    """Return train, val, test tf.data datasets and the list of class names."""
    if not config.DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.DATA_DIR}. See data/README.md."
        )

    common = dict(
        directory=config.DATA_DIR,
        validation_split=config.VAL_TEST_SPLIT,
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    val_test_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", **common)

    class_names = train_ds.class_names

    # Split the held-out 30% into validation and test halves (deterministic).
    n_batches = tf.data.experimental.cardinality(val_test_ds).numpy()
    test_ds = val_test_ds.take(n_batches // 2)
    val_ds = val_test_ds.skip(n_batches // 2)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    config.MODEL_DIR.mkdir(exist_ok=True)
    with open(config.CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)

    return train_ds, val_ds, test_ds, class_names


def load_class_names():
    with open(config.CLASS_NAMES_PATH) as f:
        return json.load(f)
