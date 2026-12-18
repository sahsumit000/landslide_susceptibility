"""Landslide Susceptibility Prediction System – command line interface.

    python main.py all                      # generate data -> train -> predict -> maps
    python main.py generate                 # create synthetic study area CSV
    python main.py train [--data FILE]      # train & evaluate models
    python main.py predict [--input FILE]   # susceptibility map / CSV predictions
"""
import argparse
import pandas as pd
from src.config import DATA_DIR
from src import data_generator, train as trainer, predict as predictor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["generate", "train", "predict", "all"])
    ap.add_argument("--data", help="CSV for training (default data/study_area.csv)")
    ap.add_argument("--input", help="CSV for prediction (default data/study_area.csv)")
    a = ap.parse_args()
    default = DATA_DIR / "study_area.csv"

    if a.command in ("generate", "all"):
        df = data_generator.build_dataset()
        print(f"Generated {len(df):,} cells -> {default}")
    if a.command in ("train", "all"):
        trainer.train(pd.read_csv(a.data or default))
    if a.command in ("predict", "all"):
        predictor.run_prediction(pd.read_csv(a.input or default))


if __name__ == "__main__":
    main()
