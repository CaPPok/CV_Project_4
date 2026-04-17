from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from util.utils import unzip_files


# Define paths for data
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DATA_DIR = DATA_DIR / "output"
CLASSIC_TRACKING_DIR = OUTPUT_DATA_DIR / "classic_tracking"
CONFIG_DIR = PROJECT_ROOT / "config"

DEFAULT_VIDEO_INPUT = RAW_DATA_DIR / "HighwayHCM.mp4"


# Define paths for models
RUNS_DIR = PROJECT_ROOT / "models" / "runs"
MODEL_ZIP = RUNS_DIR / "run1.zip"

unzip_files(MODEL_ZIP, RUNS_DIR)

BEST_MODEL_PATH = RUNS_DIR / "run1" / "weights" / "best.pt"
