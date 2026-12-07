"""Recognize a JPG/JPEG/PNG and save/display the original with bilingual labels."""

import argparse
import json
from pathlib import Path

from config import FONT_PATH, MODEL_DIR, ROOT, SEED
from utils.preprocessing import EXTENSIONS, read_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--font", type=Path, default=FONT_PATH)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "prediction.png"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Headless mode: save and print only",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.image.suffix.lower() not in EXTENSIONS:
        parser.error("Image must be JPG, JPEG or PNG.")
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0,1].")
    from utils.modeling import configure

    configure(SEED, args.cpu)
    from utils.bangla_text import annotate
    from utils.inference import Recognizer

    recognizer = Recognizer(args.model_dir)
    image = read_rgb(args.image)
    result = recognizer.result(recognizer.probabilities(image), args.threshold)
    rendered = annotate(
        image,
        [
            f"{result['english']} | {result['bangla']}",
            f"Confidence: {result['confidence']:.1%}",
        ],
        args.font,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")
    if not args.no_display:
        import cv2
        import numpy as np

        try:
            cv2.imshow(
                "Bangla Sign Recognition",
                cv2.cvtColor(np.asarray(rendered), cv2.COLOR_RGB2BGR),
            )
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
