"""Intermediate level (Week 3): XGBoost + Optuna + cost-sensitive threshold + SHAP."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (DATA_PATH, METRICS_PATH, MODEL_DIR, MODEL_PATH, RANDOM_STATE,
                    REPORT_DIR, THRESHOLD_PATH)
from src.features import build_features
from src.metrics import evaluate
from src.threshold import optimise_threshold, save_threshold

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
    from sklearn.ensemble import HistGradientBoostingClassifier

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None


def make_model(params: dict, spw: float):
    if XGBClassifier is None:
        print("xgboost not installed -> using HistGradientBoostingClassifier fallback")
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE,
                                              max_depth=params.get("max_depth", 6),
                                              learning_rate=params.get("learning_rate", 0.1))
    return XGBClassifier(scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist",
                         n_jobs=-1, random_state=RANDOM_STATE, **params)


def tune(X_tr, y_tr, X_val, y_val, spw, n_trials=20):
    from sklearn.metrics import average_precision_score
    if optuna is None or XGBClassifier is None:
        return {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1}

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        m = make_model(params, spw)
        m.fit(X_tr, y_tr)
        return average_precision_score(y_val, m.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)
    print("Best PR-AUC:", round(study.best_value, 4), study.best_params)
    return study.best_params


def main(n_trials: int = 20):
    df = pd.read_csv(DATA_PATH).sort_values("timestamp")
    X, y = build_features(df), df["is_fraud"]

    # time-aware split: train 70% / validation 15% / test 15%
    n = len(df)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    X_tr, y_tr = X.iloc[:i1], y.iloc[:i1]
    X_val, y_val = X.iloc[i1:i2], y.iloc[i1:i2]
    X_te, y_te = X.iloc[i2:], y.iloc[i2:]

    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    params = tune(X_tr, y_tr, X_val, y_val, spw, n_trials)
    model = make_model(params, spw)
    model.fit(X_tr, y_tr)

    # choose threshold on validation, report on untouched test set
    thr = optimise_threshold(y_val, model.predict_proba(X_val)[:, 1])
    test_metrics = evaluate(y_te, model.predict_proba(X_te)[:, 1], thr["threshold"])
    print("Threshold:", thr)
    print("Test metrics:", json.dumps(test_metrics, indent=2))

    joblib.dump(model, MODEL_PATH)
    save_threshold(thr, THRESHOLD_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({"params": params, "threshold": thr, "test": test_metrics}, f, indent=2)
    X_tr.sample(min(2000, len(X_tr)), random_state=RANDOM_STATE).to_csv(MODEL_DIR / "reference_sample.csv", index=False)
    X_tr.sample(min(200, len(X_tr)), random_state=RANDOM_STATE).to_csv(MODEL_DIR / "shap_background.csv", index=False)

    try:
        from src.explain import save_global_importance
        save_global_importance(model, X_te.sample(min(1000, len(X_te)), random_state=RANDOM_STATE),
                               REPORT_DIR / "shap_summary.png")
    except Exception as exc:  # SHAP is optional at train time
        print("Skipping SHAP summary:", exc)


if __name__ == "__main__":
    main()
