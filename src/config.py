
"""Central configuration for the Indian Sign Language Recognition project."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "Data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
LOG_DIR = PROJECT_ROOT / "logs"

# Dataset configuration
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_CLASSES = 24

# Image preprocessing
IMAGE_WIDTH = 64
IMAGE_HEIGHT = 64
GRAYSCALE = True

# Reproducibility
RANDOM_SEED = 42

# Dataset splitting
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# Feature extraction configuration
HOG_CELL_SIZE = 8
HOG_ORIENTATION_BINS = 9
HOG_BLOCK_CELLS = 2

# Multiclass logistic regression configuration
LEARNING_RATE = 0.1
EPOCHS = 500
L2_REGULARIZATION = 0.001
BATCH_SIZE = 128

# Create output directories when needed
OUTPUT_DIRECTORIES = (
    MODEL_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    ARTIFACT_DIR,
    LOG_DIR,
)
