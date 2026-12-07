"""Project defaults; command-line options override these values."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "images"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FONT_PATH = ROOT / "fonts" / "NotoSansBengali-Regular.ttf"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
SEED = 42
IMAGE_SIZE = 160
THRESHOLD = 0.75
LABELS = {"book": "বই", "father": "বাবা", "pen": "কলম", "uncle": "চাচা"}
