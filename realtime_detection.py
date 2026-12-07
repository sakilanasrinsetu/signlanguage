"""Webcam recognition with hand gating, probability smoothing and measured FPS."""

import argparse
import time
from pathlib import Path

from config import FONT_PATH, HAND_MODEL, MODEL_DIR, ROOT, SEED
from utils.preprocessing import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--hand-model", type=Path, default=HAND_MODEL)
    parser.add_argument("--font", type=Path, default=FONT_PATH)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--infer-every", type=int, default=1)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--mirror", action="store_true", help="Mirror displayed output only"
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=ROOT / "reports" / "webcam_performance.json",
    )
    args = parser.parse_args()
    if min(args.window, args.infer_every, args.width, args.height) < 1:
        parser.error(
            "Window, infer interval, width and height must be positive."
        )
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0,1].")
    from utils.modeling import configure

    configure(SEED, args.cpu)
    import cv2
    import numpy as np
    from PIL import Image

    from utils.bangla_text import annotate, load_font
    from utils.hand_detection import HandDetector
    from utils.inference import PredictionSmoother, Recognizer

    load_font(
        args.font
    )  # Fail before acquiring the webcam if shaping is unavailable.
    recognizer = Recognizer(args.model_dir)
    detector = HandDetector(args.hand_model)
    capture = cv2.VideoCapture(args.camera)
    smoother = PredictionSmoother(args.window)
    frames, calls, compute_seconds = 0, 0, 0.0
    fps, last_result = 0.0, None
    start = time.perf_counter()
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open webcam {args.camera}. Check device and camera permissions."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        while True:
            tick = time.perf_counter()
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError("Webcam frame capture failed.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            hands = detector.detect(rgb)
            if not hands:
                smoother.clear()
                last_result = None
                lines = ["No hands | হাত নেই"]
            else:
                if last_result is None or frames % args.infer_every == 0:
                    inference_start = time.perf_counter()
                    probabilities = recognizer.probabilities(
                        Image.fromarray(rgb)
                    )
                    compute_seconds += time.perf_counter() - inference_start
                    calls += 1
                    last_result = recognizer.result(
                        smoother.update(probabilities), args.threshold
                    )
                lines = [
                    f"{last_result['english']} | {last_result['bangla']}",
                    f"Confidence: {last_result['confidence']:.1%}",
                ]
            detector.draw(bgr, hands)
            if args.mirror:
                bgr = cv2.flip(bgr, 1)
            rendered = annotate(
                Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                lines + [f"FPS: {fps:.1f} | Q: exit"],
                args.font,
            )
            cv2.imshow(
                "Bangla Sign Recognition",
                cv2.cvtColor(np.asarray(rendered), cv2.COLOR_RGB2BGR),
            )
            key = cv2.waitKey(1) & 0xFF
            elapsed = time.perf_counter() - tick
            current_fps = 1 / max(elapsed, 1e-9)
            fps = current_fps if not frames else 0.9 * fps + 0.1 * current_fps
            frames += 1
            if key in (ord("q"), ord("Q")):
                break
    finally:
        elapsed = time.perf_counter() - start
        capture.release()
        detector.close()
        cv2.destroyAllWindows()
        write_json(
            args.metrics_output,
            {
                "frames": frames,
                "elapsed_seconds": elapsed,
                "end_to_end_fps": frames / elapsed if frames else None,
                "classifier_calls": calls,
                "average_classifier_ms": 1000 * compute_seconds / calls
                if calls
                else None,
                "model_sha256": recognizer.metadata["model_sha256"],
                "includes_capture_hand_detection_rendering": True,
            },
        )


if __name__ == "__main__":
    main()
