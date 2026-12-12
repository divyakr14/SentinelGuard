import numpy as np
import pandas as pd

from src.data_generator import generate
from src.drift import drift_report, psi
from src.features import FEATURE_NAMES, build_features
from src.threshold import optimise_threshold


def test_generator_is_imbalanced():
    df = generate(n_rows=5000, seed=1)
    assert 0.003 < df.is_fraud.mean() < 0.02


def test_features_fixed_columns():
    df = generate(n_rows=500, seed=2)
    X = build_features(df)
    assert list(X.columns) == FEATURE_NAMES
    one = build_features(df.head(1))
    assert list(one.columns) == FEATURE_NAMES
    shuffled = df.sample(100, random_state=0)
    assert len(build_features(shuffled)) == 100


def test_threshold_respects_fpr():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.01).astype(int)
    p = np.clip(rng.normal(0.2 + 0.5 * y, 0.15), 0, 1)
    res = optimise_threshold(y, p)
    assert res["fpr"] <= 0.05


def test_drift_detects_shift():
    df = generate(n_rows=4000, seed=3)
    ref = build_features(df.head(2000)).reset_index(drop=True)
    cur = build_features(df.tail(2000)).reset_index(drop=True)
    cur["log_amount"] += 1.5
    assert drift_report(ref, cur)["_overall_alert"] is True
    assert psi(np.arange(100.0), np.arange(100.0)) < 0.01
