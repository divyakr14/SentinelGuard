"""Feature engineering shared by training, API, dashboard and Lambda."""
import numpy as np
import pandas as pd

from src.data_generator import COUNTRIES, MERCHANT_CATEGORIES, TRANSACTION_TYPES

NUMERIC = ["log_amount", "device_risk_score", "ip_risk_score", "hour", "dayofweek",
           "is_night", "risk_product", "high_risk_country"]
HIGH_RISK_COUNTRIES = {"NG", "RU", "BR", "CN", "AE"}


def _onehot(series: pd.Series, prefix: str, categories) -> pd.DataFrame:
    cat = pd.Categorical(series, categories=categories)
    d = pd.get_dummies(cat, prefix=prefix).astype(int)
    d.index = series.index   # keep alignment with non-default indexes
    return d


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready matrix with a fixed column order."""
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])
    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["amount"].astype(float))
    out["device_risk_score"] = df["device_risk_score"].astype(float)
    out["ip_risk_score"] = df["ip_risk_score"].astype(float)
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["is_night"] = ((out["hour"] <= 4) | (out["hour"] >= 23)).astype(int)
    out["risk_product"] = out["device_risk_score"] * out["ip_risk_score"]
    out["high_risk_country"] = df["country"].isin(HIGH_RISK_COUNTRIES).astype(int)
    parts = [
        out,
        _onehot(df["transaction_type"], "type", TRANSACTION_TYPES),
        _onehot(df["merchant_category"], "merchant", MERCHANT_CATEGORIES),
        _onehot(df["country"], "country", COUNTRIES),
    ]
    X = pd.concat(parts, axis=1)
    X.columns = [str(c) for c in X.columns]
    return X


FEATURE_NAMES = list(build_features(pd.DataFrame([{
    "timestamp": "2025-01-01 12:00:00", "amount": 10.0, "transaction_type": "wallet",
    "merchant_category": "other", "country": "US", "device_risk_score": 0.1, "ip_risk_score": 0.1,
}])).columns)
