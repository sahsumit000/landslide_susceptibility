"""Train and evaluate susceptibility models using a spatial block split."""
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score
from sklearn.inspection import permutation_importance
from .config import FEATURES, TARGET, MODEL_DIR, OUT_DIR, SEED


def spatial_split(df, block=25, test_frac=0.3, seed=SEED):
    """Split by whole spatial blocks so test cells are not neighbours of
    training cells (avoids over-optimistic scores from spatial autocorrelation).
    Falls back to a random split if the data has no row/col columns."""
    if not {"row", "col"} <= set(df.columns):
        rng = np.random.default_rng(seed)
        return rng.random(len(df)) >= test_frac
    ids = (df["row"] // block) * 10_000 + (df["col"] // block)
    uniq = ids.unique()
    rng = np.random.default_rng(seed)
    test_blocks = set(rng.choice(uniq, int(len(uniq) * test_frac), replace=False))
    return ~ids.isin(test_blocks).values  # True = train


def get_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.06, max_iter=250, class_weight="balanced",
            random_state=SEED),
    }


def train(df: pd.DataFrame):
    MODEL_DIR.mkdir(exist_ok=True); OUT_DIR.mkdir(exist_ok=True)
    train_mask = spatial_split(df)
    X_tr, y_tr = df.loc[train_mask, FEATURES], df.loc[train_mask, TARGET]
    X_te, y_te = df.loc[~train_mask, FEATURES], df.loc[~train_mask, TARGET]
    print(f"Train cells: {len(X_tr):,} | Test cells: {len(X_te):,} | "
          f"Landslide rate: {df[TARGET].mean():.1%}")

    results, fitted = {}, {}
    plt.figure(figsize=(6, 5))
    for name, model in get_models().items():
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[name] = {
            "auc": round(roc_auc_score(y_te, prob), 4),
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "f1": round(f1_score(y_te, pred), 4),
        }
        fitted[name] = model
        fpr, tpr, _ = roc_curve(y_te, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['auc']:.3f})")
        print(f"{name:22s} AUC={results[name]['auc']:.3f}  "
              f"Acc={results[name]['accuracy']:.3f}  F1={results[name]['f1']:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves (spatially held-out test area)")
    plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(OUT_DIR / "roc_curves.png", dpi=150); plt.close()

    best = max(results, key=lambda k: results[k]["auc"])
    print(f"\nBest model: {best}")

    # Permutation importance on a test sample
    sample = X_te.sample(min(5000, len(X_te)), random_state=SEED)
    imp = permutation_importance(fitted[best], sample, y_te.loc[sample.index],
                                 scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp_s = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    plt.figure(figsize=(6, 4))
    imp_s.plot.barh(color="#d95f02")
    plt.xlabel("Drop in AUC when shuffled"); plt.title(f"Factor importance – {best}")
    plt.tight_layout(); plt.savefig(OUT_DIR / "feature_importance.png", dpi=150); plt.close()

    joblib.dump({"model": fitted[best], "name": best, "features": FEATURES},
                MODEL_DIR / "landslide_model.joblib")
    report = {"best_model": best, "metrics": results,
              "importance": imp_s.sort_values(ascending=False).round(4).to_dict()}
    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print("Top factors:", ", ".join(list(report["importance"])[:3]))
    return report
