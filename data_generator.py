"""Synthetic banking transaction generator (highly imbalanced, with fraud rings)."""
import numpy as np
import pandas as pd

from config import DATA_PATH, FRAUD_RATE, N_ROWS, RANDOM_STATE

TRANSACTION_TYPES = ["card_present", "card_not_present", "transfer", "atm", "wallet"]
MERCHANT_CATEGORIES = ["grocery", "restaurant", "travel", "electronics", "gambling",
                       "crypto", "fuel", "utilities", "luxury", "other"]
COUNTRIES = ["US", "GB", "DE", "FR", "IN", "NG", "BR", "RU", "CN", "AE"]


def generate(n_rows: int = N_ROWS, fraud_rate: float = FRAUD_RATE, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud
    n_users = max(n_rows // 20, 100)
    n_devices = max(n_rows // 15, 100)

    def block(n, fraud):
        if fraud:
            amount = rng.lognormal(5.6, 1.0, n)
            ttype = rng.choice(TRANSACTION_TYPES, n, p=[0.05, 0.50, 0.25, 0.05, 0.15])
            merch = rng.choice(MERCHANT_CATEGORIES, n, p=[0.03, 0.03, 0.12, 0.22, 0.15, 0.15, 0.02, 0.02, 0.14, 0.12])
            country = rng.choice(COUNTRIES, n, p=[0.15, 0.05, 0.05, 0.05, 0.08, 0.20, 0.10, 0.12, 0.10, 0.10])
            device = np.clip(rng.beta(5, 2.5, n), 0, 1)
            ip = np.clip(rng.beta(5, 2.5, n), 0, 1)
            hour = rng.choice(24, n, p=_hour_probs(night=True))
            # fraud rings: a small pool of devices shared by many users
            dev_id = rng.integers(0, max(n_devices // 40, 10), n)
        else:
            amount = rng.lognormal(3.6, 1.1, n)
            ttype = rng.choice(TRANSACTION_TYPES, n, p=[0.42, 0.28, 0.12, 0.08, 0.10])
            merch = rng.choice(MERCHANT_CATEGORIES, n, p=[0.24, 0.18, 0.06, 0.08, 0.02, 0.01, 0.14, 0.14, 0.03, 0.10])
            country = rng.choice(COUNTRIES, n, p=[0.55, 0.12, 0.08, 0.07, 0.06, 0.02, 0.03, 0.01, 0.03, 0.03])
            device = np.clip(rng.beta(2, 6, n), 0, 1)
            ip = np.clip(rng.beta(2, 6, n), 0, 1)
            hour = rng.choice(24, n, p=_hour_probs(night=False))
            dev_id = rng.integers(0, n_devices, n)
        return pd.DataFrame({
            "amount": amount.round(2),
            "transaction_type": ttype,
            "merchant_category": merch,
            "country": country,
            "device_risk_score": device.round(4),
            "ip_risk_score": ip.round(4),
            "hour": hour,
            "device_id": dev_id,
            "user_id": rng.integers(0, n_users, n),
            "is_fraud": int(fraud),
        })

    df = pd.concat([block(n_legit, False), block(n_fraud, True)], ignore_index=True)
    # label noise: overlap so the problem is not trivially separable
    flip = rng.random(len(df)) < 0.15
    df.loc[flip & (df.is_fraud == 1), ["device_risk_score", "ip_risk_score"]] = rng.beta(2, 6, (int((flip & (df.is_fraud == 1)).sum()), 2))
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    start = pd.Timestamp("2025-01-01")
    day = rng.integers(0, 90, len(df))
    minute = rng.integers(0, 60, len(df))
    df["timestamp"] = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(df["hour"], unit="h") + pd.to_timedelta(minute, unit="m")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", np.arange(len(df)))
    return df.drop(columns=["hour"])


def _hour_probs(night: bool):
    p = np.ones(24)
    if night:
        p[[0, 1, 2, 3, 4, 23]] = 4.0
    else:
        p[[8, 9, 12, 13, 17, 18, 19]] = 3.0
        p[[0, 1, 2, 3, 4]] = 0.4
    return p / p.sum()


if __name__ == "__main__":
    data = generate()
    data.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(data):,} rows to {DATA_PATH}  |  fraud rate = {data.is_fraud.mean():.3%}")
