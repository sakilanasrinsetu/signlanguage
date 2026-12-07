"""Keras model and reproducibility settings (normalization is saved in model)."""

import os


def configure(seed, cpu=False, threads=4):
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    return tf


def build_model(
    size, classes, dropout, learning_rate, alpha=0.35, weights="imagenet"
):
    import tensorflow as tf

    layers = tf.keras.layers
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(size, size, 3),
        include_top=False,
        weights=weights,
        alpha=alpha,
    )
    backbone.trainable = False
    inputs = layers.Input((size, size, 3), name="rgb_0_255")
    # No horizontal flip: handedness may be linguistically significant.
    x = layers.RandomRotation(0.035, fill_mode="reflect")(inputs)
    x = layers.RandomTranslation(0.06, 0.06, fill_mode="reflect")(x)
    x = layers.RandomZoom(0.08, fill_mode="reflect")(x)
    x = layers.RandomContrast(0.15)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = backbone(
        x, training=False
    )  # Keep pretrained batch normalization fixed.
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    output = layers.Dense(
        classes, activation="softmax", name="sign_probabilities"
    )(x)
    model = tf.keras.Model(inputs, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_dataset(x, y, batch_size, training=False, seed=42):
    import tensorflow as tf

    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        dataset = dataset.shuffle(
            len(y), seed=seed, reshuffle_each_iteration=True
        )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return dataset.batch(batch_size).with_options(options).prefetch(1)
