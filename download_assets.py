"""Download the official MediaPipe hand model (classifier weights load on training)."""

import argparse
import os
import urllib.request
from pathlib import Path

from config import HAND_MODEL

URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=HAND_MODEL)
    args = parser.parse_args()
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.destination.with_suffix(".download")
    try:
        with (
            urllib.request.urlopen(URL, timeout=90) as response,
            temporary.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temporary.stat().st_size < 100000:
            raise ValueError("Downloaded hand model is unexpectedly small.")
        os.replace(temporary, args.destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {args.destination}")


if __name__ == "__main__":
    main()
