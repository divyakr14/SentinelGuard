"""Advanced level: unsupervised anomaly detection (Isolation Forest + autoencoder)."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from config import DATA_PATH, MODEL_DIR, RANDOM_STATE, REPORT_DIR
from src.features import build_features


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = build_features(df), df["is_fraud"]
    legit = X[y == 0].sample(min(40000, int((y == 0).sum())), random_state=RANDOM_STATE)
    eval_idx = X.sample(min(50000, len(X)), random_state=1).index

    # 1) Isolation Forest (trained on mostly-legit data)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(legit)
    iso_score = -iso.score_samples(X.loc[eval_idx])

    # 2) Autoencoder (MLP bottleneck, reconstruction error as anomaly score)
    scaler = StandardScaler().fit(legit)
    ae = MLPRegressor(hidden_layer_sizes=(16, 6, 16), max_iter=60, random_state=RANDOM_STATE)
    Z = scaler.transform(legit)
    ae.fit(Z, Z)
    Ze = scaler.transform(X.loc[eval_idx])
    ae_score = ((ae.predict(Ze) - Ze) ** 2).mean(axis=1)

    out = {}
    for name, s in {"isolation_forest": iso_score, "autoencoder": ae_score}.items():
        yy = y.loc[eval_idx]
        out[name] = {"roc_auc": float(roc_auc_score(yy, s)), "pr_auc": float(average_precision_score(yy, s))}
        print(name, out[name])

    joblib.dump({"iso": iso, "scaler": scaler, "ae": ae}, MODEL_DIR / "anomaly.joblib")
    with open(REPORT_DIR / "metrics_anomaly.json", "w") as f:
        json.dump(out, f, indent=2)


def anomaly_score(bundle, X: pd.DataFrame) -> np.ndarray:
    """Blend of normalised IF + AE scores (use as an extra feature or analyst signal)."""
    iso = -bundle["iso"].score_samples(X)
    Z = bundle["scaler"].transform(X)
    ae = ((bundle["ae"].predict(Z) - Z) ** 2).mean(axis=1)
    rank = lambda a: (a.argsort().argsort() / max(len(a) - 1, 1))
    return 0.5 * rank(iso) + 0.5 * rank(ae)


if __name__ == "__main__":
    main()
