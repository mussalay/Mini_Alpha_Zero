from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

# Dataset
DATASET_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
DATASET_SIZE = 1_000_000

RAW_DATASET_PATH = RAW_DIR / "chess_positions.csv"

# Data splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# Board encoding
INPUT_CHANNELS = 18
BOARD_SIZE = 8
NUM_MOVES = 1968

# Training
DEVICE = "cpu"
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 5

# ResNet
RESNET_CHANNELS = 64
RESIDUAL_BLOCKS = 3

# Value normalization
VALUE_SCALE = 400

# MCTS
MCTS_SIMULATIONS = 64
C_PUCT = 1.5
