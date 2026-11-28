"""
Configuration parameters for MARVEL Route A testing.
"""
import os

TEST_SET = "maps_test"
LOAD_FOLDER_NAME = os.environ.get("MARVEL_TEST_FOLDER", "route_a")
load_path = os.environ.get("MARVEL_TEST_LOAD_PATH", f"model/{LOAD_FOLDER_NAME}")
gifs_path = f"results/gifs/{LOAD_FOLDER_NAME}"
LOAD_MODEL = True
SAVE_IMG_GAP = 50
SAVE_GIFS = False
GREEDY = True
NUM_RUN = 1
NUM_TEST = 100

# Sim parameters
USE_CONTINUOUS_SIM = True
NUM_SIM_STEPS = 6
MAX_EPISODE_STEP = 128
VELOCITY = 1
YAW_RATE = 35  # in degrees

# Heading parameters
NUM_ANGLES_BIN = 36
NUM_HEADING_CANDIDATES = 3

# Map and planning resolution
CELL_SIZE = 0.4  # meter
NODE_RESOLUTION = 4.0  # meter
FRONTIER_CELL_SIZE = 2 * CELL_SIZE

# Map representation
FREE = 255
OCCUPIED = 1
UNKNOWN = 127

# Sensor and utility range
MIN_UTILITY = 1

# Updating map range w.r.t the robot
UPDATING_MAP_SIZE = 15 * NODE_RESOLUTION

# Testing parameters
NUM_META_AGENT = int(os.environ.get("MARVEL_TEST_META_AGENT", 20))
INITIAL_EXPLORED_RATE = 0.90

# Network parameters
BASE_NODE_INPUT_DIM = 6
INTENT_INPUT_DIM = 4
NODE_INPUT_DIM = BASE_NODE_INPUT_DIM + INTENT_INPUT_DIM
EMBEDDING_DIM = 128

# Graph parameters
NUM_NODE_NEIGHBORS = 5
K_SIZE = NUM_NODE_NEIGHBORS ** 2

# GPU usage
USE_GPU = False
NUM_GPU = 0
