"""SOTA: online learning with River - adapt to new fraud patterns in real time."""
import pandas as pd

from config import DATA_PATH
from src.features import build_features


def main(n: int = 50000):
    try:
        from river import compose, forest, metrics, preprocessing
    except ImportError:
        print("pip install river")
        return
    df = pd.read_csv(DATA_PATH).sort_values("timestamp").head(n)
    X, y = build_features(df), df["is_fraud"]

    model = compose.Pipeline(preprocessing.StandardScaler(), forest.ARFClassifier(n_models=5, seed=42))
    auc, rec = metrics.ROCAUC(), metrics.Recall()
    for xi, yi in zip(X.to_dict("records"), y):
        p = model.predict_proba_one(xi).get(1, 0.0)
        auc.update(yi, p)
        rec.update(yi, p > 0.3)          # prequential (test-then-train) evaluation
        model.learn_one(xi, yi)
    print("Prequential ROC-AUC:", auc, "| Recall@0.3:", rec)


if __name__ == "__main__":
    main()
