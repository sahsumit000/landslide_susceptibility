"""Predict susceptibility, classify it, and draw maps."""
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LightSource
from .config import (FEATURES, MODEL_DIR, OUT_DIR, CLASS_BINS, CLASS_NAMES,
                     CLASS_COLORS, TARGET)


def load_model():
    return joblib.load(MODEL_DIR / "landslide_model.joblib")


def classify(prob):
    idx = np.digitize(prob, CLASS_BINS[1:-1])
    return np.array(CLASS_NAMES)[idx]


def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    bundle = load_model()
    out = df.copy()
    out["susceptibility"] = bundle["model"].predict_proba(out[bundle["features"]])[:, 1]
    out["class"] = classify(out["susceptibility"].values)
    return out


def _grid(df, col):
    n_r, n_c = df["row"].max() + 1, df["col"].max() + 1
    g = np.full((n_r, n_c), np.nan)
    g[df["row"].values, df["col"].values] = df[col].values
    return g


def plot_inputs(df):
    OUT_DIR.mkdir(exist_ok=True)
    panels = [("elevation", "Elevation (m)", "terrain"), ("slope", "Slope (°)", "magma"),
              ("rainfall", "Annual rainfall (mm)", "Blues"),
              ("dist_river", "Distance to river (m)", "viridis")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for a, (c, t, cm) in zip(ax, panels):
        im = a.imshow(_grid(df, c), cmap=cm); a.set_title(t); a.axis("off")
        plt.colorbar(im, ax=a, fraction=0.046)
    plt.tight_layout(); plt.savefig(OUT_DIR / "input_factors.png", dpi=130); plt.close()


def plot_susceptibility(df, show_inventory=True):
    """df must contain row, col, susceptibility (+ elevation for hillshade)."""
    OUT_DIR.mkdir(exist_ok=True)
    prob = _grid(df, "susceptibility")
    cmap = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(CLASS_BINS, cmap.N)
    fig, ax = plt.subplots(figsize=(8, 7))
    if "elevation" in df:
        hs = LightSource(azdeg=315, altdeg=45).hillshade(_grid(df, "elevation"), vert_exag=0.5)
        ax.imshow(hs, cmap="gray")
    ax.imshow(prob, cmap=cmap, norm=norm, alpha=0.65)
    if show_inventory and TARGET in df:
        ls = df[df[TARGET] == 1]
        ax.scatter(ls["col"], ls["row"], s=1.2, c="k", alpha=0.5, label="Known landslides")
        ax.legend(loc="lower left", markerscale=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS]
    ax.legend(handles + ax.get_legend_handles_labels()[0],
              CLASS_NAMES + ax.get_legend_handles_labels()[1],
              loc="upper right", title="Susceptibility", fontsize=8)
    ax.set_title("Landslide Susceptibility Map"); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT_DIR / "susceptibility_map.png", dpi=150); plt.close()


def run_prediction(df: pd.DataFrame, make_maps=True):
    out = predict_df(df)
    OUT_DIR.mkdir(exist_ok=True)
    out.to_csv(OUT_DIR / "predictions.csv", index=False)
    summary = out["class"].value_counts(normalize=True).reindex(CLASS_NAMES).fillna(0)
    print("Share of area by susceptibility class:")
    print((summary * 100).round(1).astype(str) + " %")
    if make_maps and {"row", "col"} <= set(out.columns):
        plot_inputs(out); plot_susceptibility(out)
        print(f"Maps saved in {OUT_DIR}")
    return out
