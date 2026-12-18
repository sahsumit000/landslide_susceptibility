"""Synthetic study-area generator.

Creates a realistic-looking mountain terrain (DEM) and derives slope, aspect,
curvature, rainfall, distance-to-river/road, NDVI and geology. Landslide
inventory points are simulated from a hidden physical-style risk function.

To use REAL data instead, build a CSV with the columns listed in
config.FEATURES (+ 'landslide', optional 'row','col') and run:
    python main.py train --data data/your_file.csv
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, distance_transform_edt, laplace
from .config import GRID_SIZE, CELL_SIZE, SEED, TARGET


def _norm(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def _z(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def generate_terrain(size=GRID_SIZE, cell=CELL_SIZE, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- DEM: large ridges + finer relief --------------------------------
    coarse = gaussian_filter(rng.standard_normal((size, size)), 22)
    fine = gaussian_filter(rng.standard_normal((size, size)), 5)
    dem = _norm(_norm(coarse) + 0.25 * _norm(fine)) ** 1.15
    elevation = 300 + 2400 * dem

    # --- Terrain derivatives ----------------------------------------------
    gy, gx = np.gradient(elevation, cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
    curvature = laplace(elevation) / cell**2

    # --- Rainfall: orographic effect + smooth spatial noise ---------------
    rainfall = (1100 + 0.45 * (elevation - 300)
                + 350 * _z(gaussian_filter(rng.standard_normal((size, size)), 30)))
    rainfall = np.clip(rainfall, 600, 3500)

    # --- Streams: lowest smoothed terrain -> river mask --------------------
    smooth = gaussian_filter(elevation, 3)
    river = smooth < np.percentile(smooth, 6)
    dist_river = distance_transform_edt(~river) * cell

    # --- Road: a winding line across the area -----------------------------
    road = np.zeros((size, size), bool)
    xs = np.arange(size)
    ys = (size * 0.5 + size * 0.25 * np.sin(xs / size * 2 * np.pi * 1.5)).astype(int)
    road[ys, xs] = True
    dist_road = distance_transform_edt(~road) * cell

    # --- Vegetation & geology ---------------------------------------------
    ndvi = np.clip(0.85 - 0.45 * _norm(elevation)
                   + 0.08 * _z(gaussian_filter(rng.standard_normal((size, size)), 8)),
                   0.05, 0.9)
    g = gaussian_filter(rng.standard_normal((size, size)), 18)
    geology = np.digitize(g, np.quantile(g, [0.3, 0.6, 0.85]))  # 0..3

    rr, cc = np.mgrid[0:size, 0:size]
    df = pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(),
        "elevation": elevation.ravel(), "slope": slope.ravel(),
        "aspect": aspect.ravel(), "curvature": curvature.ravel(),
        "rainfall": rainfall.ravel(), "dist_river": dist_river.ravel(),
        "dist_road": dist_road.ravel(), "ndvi": ndvi.ravel(),
        "geology": geology.ravel(),
    })
    return df


def simulate_landslides(df: pd.DataFrame, prevalence=0.08, seed=SEED) -> pd.DataFrame:
    """Add a binary 'landslide' column using a hidden, noisy risk function."""
    rng = np.random.default_rng(seed + 1)
    geo_w = np.array([-0.7, -0.1, 0.4, 0.9])[df["geology"].astype(int)]
    south_facing = np.cos(np.radians(df["aspect"] - 180))  # wetter/weathered slopes
    z = (1.1 * _z(np.minimum(df["slope"], 45))
         + 0.8 * _z(df["rainfall"])
         - 0.6 * _z(df["ndvi"])
         - 0.35 * _z(np.log1p(df["dist_road"]))
         - 0.25 * _z(np.log1p(df["dist_river"]))
         + 0.2 * south_facing
         + 0.15 * _z(df["curvature"].clip(-1, 1))
         + geo_w
         + rng.normal(0, 0.7, len(df)))
    # Find intercept giving the desired landslide prevalence
    lo, hi = -15.0, 5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        p = (1 / (1 + np.exp(-(z + mid)))).mean()
        lo, hi = (mid, hi) if p < prevalence else (lo, mid)
    prob = 1 / (1 + np.exp(-(z + mid)))
    out = df.copy()
    out[TARGET] = (rng.random(len(df)) < prob).astype(int)
    return out


def build_dataset(save=True) -> pd.DataFrame:
    from .config import DATA_DIR
    df = simulate_landslides(generate_terrain())
    if save:
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(DATA_DIR / "study_area.csv", index=False)
    return df
