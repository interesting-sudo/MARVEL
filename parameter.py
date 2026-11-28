"""
Configuration parameters for MARVEL Route A simulation and training.
Supports environment variable overrides for reproducible fine-tuning runs.
"""
import os

FOLDER_NAME = os.environ.get("MARVEL_FOLDER_NAME", "route_a")
LOAD_FOLDER_NAME = os.environ.get("MARVEL_LOAD_FOLDER_NAME", "MARVEL")
model_path = f"model/{FOLDER_NAME}"
load_path = f"load_model/{LOAD_FOLDER_NAME}"
WARMSTART_PATH = os.environ.get("MARVEL_WARMSTART_PATH", f"{load_path}/checkpoint.pth")
RESUME_CHECKPOINT = os.environ.get("MARVEL_RESUME_CKPT", "")
train_path = f"train/{FOLDER_NAME}"
gifs_path = f"gifs/{FOLDER_NAME}"

# save training data
SUMMARY_WINDOW = 32
LOAD_MODEL = True
SAVE_IMG_GAP = int(os.environ.get("MARVEL_SAVE_IMG_GAP", 100000))
NUM_EPISODE_BUFFER = 40

# Sim parameters
N_AGENTS = int(os.environ.get("MARVEL_N_AGENTS", 4))
USE_CONTINUOUS_SIM = True
NUM_SIM_STEPS = 6
VELOCITY = 1
YAW_RATE = 35  # in degrees

# Heading parameters
FOV = 120   # in degrees
V_FOV = 60
MOUNTING_ANGLE = 15  # downwards
NUM_ANGLES_BIN = 36
NUM_HEADING_CANDIDATES = 3
DRONE_HEIGHT = 2

# map and planning resolution
CELL_SIZE = 0.4  # meter
NODE_RESOLUTION = 4.0  # meter
FRONTIER_CELL_SIZE = 2 * CELL_SIZE

# map representation
FREE = 255
OCCUPIED = 1
UNKNOWN = 127

# sensor and utility range
SENSOR_RANGE = 10  # meter
UTILITY_RANGE = 0.9 * SENSOR_RANGE
MIN_UTILITY = 1

# updating map range w.r.t the robot
UPDATING_MAP_SIZE = 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION

# training parameters
MAX_EPISODE_STEP = 128
REPLAY_SIZE = int(os.environ.get("MARVEL_REPLAY_SIZE", 10000))
MINIMUM_BUFFER_SIZE = int(os.environ.get("MARVEL_MIN_BUFFER", 2000))
BATCH_SIZE = int(os.environ.get("MARVEL_BATCH_SIZE", 256))
LR = float(os.environ.get("MARVEL_LR", 1e-5))
INTENT_LR = float(os.environ.get("MARVEL_INTENT_LR", 2e-4))
UPDATES_PER_EPISODE = int(os.environ.get("MARVEL_UPDATES_PER_EP", 4))
GAMMA = 1
NUM_META_AGENT = int(os.environ.get("MARVEL_NUM_META_AGENT", 24))
OVERLAP_PENALTY_WEIGHT = float(os.environ.get("MARVEL_OVERLAP_W", 0.9))
WARMSTART_LOG_ALPHA = float(os.environ.get("MARVEL_LOG_ALPHA", -4.5))
MAX_FINETUNE_EPISODES = int(os.environ.get("MARVEL_MAX_EPISODES", 5000))
SNAPSHOT_INTERVAL = int(os.environ.get("MARVEL_SNAPSHOT_INTERVAL", 500))
SAVE_INTERVAL = int(os.environ.get("MARVEL_SAVE_INTERVAL", 32))

# network parameters
BASE_NODE_INPUT_DIM = 6
INTENT_INPUT_DIM = 4
NODE_INPUT_DIM = BASE_NODE_INPUT_DIM + INTENT_INPUT_DIM
EMBEDDING_DIM = 128

# Graph parameters
NUM_NODE_NEIGHBORS = 5
K_SIZE = NUM_NODE_NEIGHBORS ** 2
NODE_PADDING_SIZE = 360

# GPU usage
USE_GPU = False
USE_GPU_GLOBAL = True
NUM_GPU = 1

USE_WANDB = False
TRAIN_ALGO = 3
# 0: SAC, 1: MAAC, 2: Ground Truth, 3: MAAC and Ground Truth
