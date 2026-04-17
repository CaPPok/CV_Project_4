from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# Define paths for data
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DATA_DIR = DATA_DIR / "output"
CLASSIC_TRACKING_DIR = OUTPUT_DATA_DIR / "classic_tracking"
CONFIG_DIR = PROJECT_ROOT / "config"

DEFAULT_VIDEO_INPUT = RAW_DATA_DIR / "HighwayHCM.mp4"
