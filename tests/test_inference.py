"""Unknown decisions, smoothing resets, and Bengali shaping smoke tests."""

import unittest

import numpy as np
from PIL import Image

from config import FONT_PATH
from utils.bangla_text import annotate
from utils.inference import PredictionSmoother, Recognizer


class InferenceTests(unittest.TestCase):
    def test_unknown_threshold_and_labels(self):
        recognizer = Recognizer.__new__(Recognizer)
        recognizer.labels = [
            {"index": 0, "english": "Book", "bangla": "বই"},
            {"index": 1, "english": "Father", "bangla": "বাবা"},
        ]
        recognizer.threshold = 0.75
        self.assertFalse(recognizer.result(np.array([0.6, 0.4]))["known"])
        result = recognizer.result(np.array([0.1, 0.9]))
        self.assertEqual(result["bangla"], "বাবা")
        self.assertTrue(result["known"])
        with self.assertRaises(ValueError):
            recognizer.result(np.array([0.1, 0.9]), 1.1)

    def test_no_hand_reset_and_bounded_smoothing(self):
        smoother = PredictionSmoother(2)
        smoother.update([1, 0])
        np.testing.assert_allclose(smoother.update([0, 1]), [0.5, 0.5])
        np.testing.assert_allclose(smoother.update([0, 1]), [0, 1])
        smoother.clear()
        np.testing.assert_allclose(smoother.update([1, 0]), [1, 0])

    def test_bengali_rendering(self):
        image = Image.new("RGB", (640, 480), "white")
        result = annotate(
            image,
            ["Book | বই", "Father | বাবা", "Pen | কলম", "Uncle | চাচা"],
            FONT_PATH,
        )
        self.assertNotEqual(result.tobytes(), image.tobytes())
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
