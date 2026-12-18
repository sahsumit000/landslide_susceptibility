"""Central configuration for the Landslide Susceptibility Prediction System."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

GRID_SIZE = 200        # cells per side of the synthetic study area
CELL_SIZE = 30.0       # metres per cell (like a 30 m DEM)
SEED = 42

# Input features (same names are expected in any real dataset you plug in)
FEATURES = [
    "elevation",        # m above sea level
    "slope",            # degrees
    "aspect",           # degrees from north (0-360)
    "curvature",        # terrain curvature (+ convex / - concave)
    "rainfall",         # mean annual rainfall, mm
    "dist_river",       # distance to nearest stream, m
    "dist_road",        # distance to nearest road, m
    "ndvi",             # vegetation index (0-1)
    "geology",          # 0 = hard rock ... 3 = weak/colluvium
]
TARGET = "landslide"    # 1 = landslide observed, 0 = none

# Susceptibility classes by predicted probability
CLASS_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
CLASS_NAMES = ["Very Low", "Low", "Moderate", "High", "Very High"]
CLASS_COLORS = ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]
