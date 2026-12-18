# Landslide Susceptibility Prediction System

Predicts which areas are more likely to experience landslides using
**rainfall, slope, elevation** and other geographical factors
(aspect, curvature, distance to rivers/roads, vegetation/NDVI, geology).

## Quick start
```bash
pip install -r requirements.txt
python main.py all          # generate data -> train -> predict -> maps
streamlit run app.py        # optional dashboard
```

## Project structure
```
landslide_susceptibility/
├── main.py                 # CLI: generate | train | predict | all
├── app.py                  # Streamlit dashboard (map + single-location checker)
├── requirements.txt
├── src/
│   ├── config.py           # features, class bins, colours, paths
│   ├── data_generator.py   # synthetic DEM + factors + landslide inventory
│   ├── train.py            # Logistic Regression / Random Forest / Gradient Boosting
│   └── predict.py          # probability -> 5 classes, maps, CSV export
├── data/study_area.csv     # generated dataset (one row per 30 m cell)
├── models/landslide_model.joblib
└── outputs/                # susceptibility_map.png, input_factors.png,
                            # roc_curves.png, feature_importance.png,
                            # metrics.json, predictions.csv
```

## How it works
1. **Data** – each grid cell has elevation, slope, aspect, curvature, rainfall,
   distance to river/road, NDVI and geology, plus a 0/1 `landslide` label.
2. **Training** – three models are compared. Evaluation uses a **spatial block
   split** (whole 25x25-cell blocks held out) so scores are not inflated by
   neighbouring cells.
3. **Best model** (by AUC) is saved and used to give every cell a probability.
4. **Classes** – Very Low (<0.2), Low, Moderate, High, Very High (>0.8).
5. **Outputs** – hillshaded susceptibility map with known landslides overlaid,
   ROC curves and factor-importance chart.

## Using REAL data
The bundled data is **synthetic** (for demonstration). To use a real area:
1. Derive rasters from a DEM (e.g. SRTM/ALOS 30 m): elevation, slope, aspect,
   curvature. Add rainfall (CHIRPS/WorldClim), NDVI (Sentinel-2/Landsat),
   geology, and distance rasters (rivers, roads).
2. Sample all rasters to a table with the columns in `src/config.py:FEATURES`,
   plus `landslide` (1 at mapped landslide cells, 0 at sampled non-landslide
   cells) and optionally `row`, `col` for map drawing.
3. Run:
```bash
python main.py train   --data data/my_area.csv
python main.py predict --input data/my_area.csv
```

## Notes & limitations
- Probabilities from class-balanced models are relative susceptibility
  scores, not true event probabilities.
- Results on synthetic data demonstrate the pipeline only; real-world use needs
  a verified landslide inventory and field validation.
