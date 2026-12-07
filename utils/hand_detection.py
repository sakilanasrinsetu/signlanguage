"""MediaPipe Tasks hand detection, independent of the gesture classifier."""

import time
from pathlib import Path

# Anatomical connections, each hand has 21 normalized landmarks.
CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


class HandDetector:
    def __init__(self, model_path, confidence=0.5):
        import mediapipe as mp

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Hand detector asset missing: {model_path}. "
                "Run python download_assets.py first."
            )
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
        self.timestamp = -1

    def detect(self, rgb):
        self.timestamp = max(self.timestamp + 1, int(time.monotonic() * 1000))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        return self.detector.detect_for_video(
            image, self.timestamp
        ).hand_landmarks

    @staticmethod
    def draw(bgr, hands):
        import cv2

        height, width = bgr.shape[:2]
        for hand in hands:
            points = [
                (
                    max(0, min(width - 1, int(p.x * width))),
                    max(0, min(height - 1, int(p.y * height))),
                )
                for p in hand
            ]
            for a, b in CONNECTIONS:
                cv2.line(bgr, points[a], points[b], (50, 220, 80), 2)
            for point in points:
                cv2.circle(bgr, point, 3, (0, 180, 255), -1)
            xs, ys = zip(*points)
            cv2.rectangle(
                bgr, (min(xs), min(ys)), (max(xs), max(ys)), (50, 220, 80), 2
            )

    def close(self):
        self.detector.close()
