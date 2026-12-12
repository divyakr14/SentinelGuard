"""SOTA: federated learning simulation (FedAvg on logistic regression, no raw data shared).

Each 'bank' trains locally on its own partition; only weights are averaged by the server.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import DATA_PATH, RANDOM_STATE
from src.features import build_features


def main(n_banks: int = 4, rounds: int = 8):
    df = pd.read_csv(DATA_PATH).sample(80000, random_state=RANDOM_STATE)
    X, y = build_features(df), df["is_fraud"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    parts = np.array_split(np.random.default_rng(RANDOM_STATE).permutation(len(Xtr)), n_banks)

    d = Xtr.shape[1]
    w_global, b_global = np.zeros(d), np.zeros(1)
    for r in range(rounds):
        ws, bs, sizes = [], [], []
        for idx in parts:
            clf = SGDClassifier(loss="log_loss", class_weight="balanced", alpha=1e-4, random_state=r)
            clf.partial_fit(Xtr[idx][:5], ytr[idx][:5], classes=[0, 1])   # init shapes
            clf.coef_, clf.intercept_ = w_global.reshape(1, -1).copy(), b_global.copy()
            for _ in range(3):
                clf.partial_fit(Xtr[idx], ytr[idx])
            ws.append(clf.coef_.ravel()); bs.append(clf.intercept_); sizes.append(len(idx))
        w_global = np.average(ws, axis=0, weights=sizes)
        b_global = np.average(bs, axis=0, weights=sizes)
        proba = 1 / (1 + np.exp(-(Xte @ w_global + b_global)))
        print(f"round {r + 1}: PR-AUC = {average_precision_score(yte, proba):.4f}")


if __name__ == "__main__":
    main()
