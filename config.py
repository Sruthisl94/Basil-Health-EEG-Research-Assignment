from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Dataset
SUBJECTS = range(21, 51)
RUNS = [1, 2]
CHANNELS = ["Fp1", "Fp2"]

# Preprocessing
SAMPLING_FREQUENCY = 160
LOW_CUTOFF = 1.0
HIGH_CUTOFF = 40.0
WINDOW_SECONDS = 6

# Recurrence analysis
TARGET_RR = 0.05
MIN_DIAGONAL_LINE = 2
MIN_VERTICAL_LINE = 2

# Embedding dimensions (to be filled after FNN analysis)
EMBEDDING_DIMENSIONS = {
    "Fp1": 6,
    "Fp2": 6
}