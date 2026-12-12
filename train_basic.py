"""Basic level (Weeks 1-2): LogReg + Random Forest with SMOTE."""
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_PATH, MODEL_DIR, RANDOM_STATE, REPORT_DIR
from src.features import build_features
from src.metrics import evaluate

try:
    from imblearn.over_sampling import SMOTE
except ImportError:  # graceful fallback
    SMOTE = None


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = build_features(df), df["is_fraud"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    if SMOTE is not None:
        X_res, y_res = SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
        print(f"SMOTE: {int(y_tr.sum())} -> {int(y_res.sum())} fraud rows")
        cw = None
    else:
        print("imbalanced-learn not installed; using class_weight='balanced' instead of SMOTE")
        X_res, y_res, cw = X_tr, y_tr, "balanced"

    models = {
        "logistic_regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=1000, class_weight=cw))]),
        "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, min_samples_leaf=2,
                                                class_weight=cw, random_state=RANDOM_STATE),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_res, y_res)
        proba = model.predict_proba(X_te)[:, 1]
        results[name] = evaluate(y_te, proba, 0.5)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        r = results[name]
        print(f"{name:20s} recall={r['recall']:.3f} fpr={r['false_positive_rate']:.3f} pr_auc={r['pr_auc']:.3f}")

    with open(REPORT_DIR / "metrics_basic.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
