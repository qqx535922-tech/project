"""Fixed, public experiment configuration (manuscript Table III)."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TRAJGAN_DATA", ROOT / "data")).expanduser().resolve()
# Bounds: west, south, east, north. Fixed study regions for this reproduction protocol.
DATASETS = {
    "tdrive": dict(bbox=(115.7, 39.4, 117.4, 41.6), n=32000, sigma={0.5:4.613, 1.0:2.410}, network="drive"),
    "geolife": dict(bbox=(115.7, 39.4, 117.4, 41.6), n=6400, sigma={0.5:9.564, 1.0:4.884}, network="all"),
    "porto": dict(bbox=(-8.75, 41.05, -8.45, 41.30), n=64000, sigma={0.5:3.383, 1.0:1.811}, network="drive"),
}
MAX_SPEED = 180.0
GAP_SECONDS = 1800
MIN_SEGMENTS, MAX_SEGMENTS = 5, 200
BATCH, EPOCHS, CLIP = 64, 100, 1.0
LR, BETAS = 2e-4, (0.5, 0.999)
SEEDS = (42, 43, 44)
SPLIT_SEED = 42
GAT_DIM, GAT_HEADS, HIDDEN = 64, 4, 128
SEG_EMB, HOUR_EMB, DAY_EMB = 64, 16, 8
HMM_RADIUS, HMM_SIGMA, HMM_BETA, HMM_CANDIDATES = 150., 30., 50., 8
LENGTH_BIN_KM = 1.0
# Reproduction protocol: defaults are fixed for all reported runs.
TRAIN_RATIO = 0.75
MIA_SIZE = 300
PUBLIC_POOL_SIZE = 1000
SENSITIVITY_SIZE = 300
GPS_NOISE_M = 20.0
DEAD_END_PENALTY = 10.0
EVAL_BATCH = 32
PRIVACY_BUDGETS = (0.5, 1.0)
VARIANTS = ("full", "no_gat", "no_attention")
