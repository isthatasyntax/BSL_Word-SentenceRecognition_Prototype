import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("BSL_DATA_DIR", ROOT / "data"))
MODEL_DIR = ROOT / "models"                 # your own trained model
PRETRAINED_DIR = MODEL_DIR / "pretrained"   # the model behind the reported results
LOG_DIR = ROOT / "logs"

LABELS = ["ME", "LOVE", "YOU", "COFFEE", "TEA", "YES", "NOTHING"]


def sessions():
    """Session folders found in DATA_DIR, e.g. ['s1', 's2']."""
    if not DATA_DIR.exists():
        return []
    return sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())

# Camera
CAMERA_INDEX = 1
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Features
SEQ_LEN = 30             # frames per clip after resampling
USE_ARM_REACH = False    # pose depth estimate; unreliable between postures
USE_POINTING = True      # index fingertip nearer the camera than its knuckle
USE_HAND_SIZE = True     # apparent hand size relative to shoulder width

# Training
AUGMENT_COPIES = 10
RESTING_HAND_PROB = 0.5
RESTING_HAND_RATIO = 0.5
VAL_FRACTION = 0.15
EPOCHS = 60
BATCH_SIZE = 32
PATIENCE = 10
SEED = 42

# Live recognition
WINDOW_SECONDS = 2.5
PREDICT_EVERY = 3
CONFIDENCE = 0.80
STABLE_PREDICTIONS = 3
COOLDOWN_SECONDS = 0.8
SEQUENCE_TIMEOUT = 5.0

PHRASES = {
    ("ME", "LOVE", "YOU"): "I love you",
    ("YOU", "LOVE", "COFFEE"): "Do you love coffee?",
    ("YOU", "LOVE", "TEA"): "Do you love tea?",
    ("ME", "LOVE", "COFFEE"): "I love coffee",
    ("ME", "LOVE", "TEA"): "I love tea",
    ("YES",): "Yes",
}
