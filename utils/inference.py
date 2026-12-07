"""The only model loading and prediction path used by both applications."""

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np

from utils.preprocessing import image_array


class Recognizer:
    def __init__(self, model_dir):
        import tensorflow as tf

        root = Path(model_dir)
        required = ["best_model.keras", "class_labels.json", "metadata.json"]
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing model artifacts: {missing}. Run train_model.py first."
            )
        self.metadata = json.loads(
            (root / "metadata.json").read_text(encoding="utf-8")
        )
        self.labels = json.loads(
            (root / "class_labels.json").read_text(encoding="utf-8")
        )
        digest = hashlib.sha256(
            (root / "best_model.keras").read_bytes()
        ).hexdigest()
        if digest != self.metadata["model_sha256"]:
            raise ValueError(
                "Model checksum mismatch; restore a consistent trained bundle."
            )
        self.model = tf.keras.models.load_model(
            root / "best_model.keras", compile=False
        )
        self.size = int(self.metadata["image_size"])
        self.threshold = float(self.metadata["threshold"])
        if self.model.output_shape[-1] != len(self.labels):
            raise ValueError("Model output and class label counts differ.")
        if [entry["index"] for entry in self.labels] != list(
            range(len(self.labels))
        ):
            raise ValueError(
                "Class labels must be in contiguous model-output order."
            )
        # Trace once to avoid Python/Keras layer overhead in every video frame.
        self._predict = tf.function(
            lambda batch: self.model(batch, training=False),
            input_signature=[
                tf.TensorSpec((None, self.size, self.size, 3), tf.float32)
            ],
        )
        self.probabilities_from_array(
            np.zeros((self.size, self.size, 3), np.float32)
        )

    def probabilities_from_array(self, array):
        return self._predict(np.asarray(array, np.float32)[None, ...]).numpy()[
            0
        ]

    def probabilities(self, image):
        return self.probabilities_from_array(image_array(image, self.size))

    def result(self, probabilities, threshold=None):
        threshold = self.threshold if threshold is None else threshold
        if not 0 < threshold <= 1:
            raise ValueError("Confidence threshold must be in (0,1].")
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        known = confidence >= threshold
        label = self.labels[index]
        return {
            "english": label["english"] if known else "Unknown Sign",
            "bangla": label["bangla"] if known else "অজানা সংকেত",
            "confidence": confidence,
            "known": known,
            "candidate": label["english"],
            "probabilities": {
                entry["english"]: float(probabilities[i])
                for i, entry in enumerate(self.labels)
            },
        }


class PredictionSmoother:
    """Average a bounded recent window; clear immediately on no-hand frames."""

    def __init__(self, window=5):
        if window < 1:
            raise ValueError("Smoothing window must be positive.")
        self.values = deque(maxlen=window)

    def update(self, probabilities):
        self.values.append(np.array(probabilities, copy=True))
        return np.mean(self.values, axis=0)

    def clear(self):
        self.values.clear()
