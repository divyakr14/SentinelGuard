"""Drift detection: PSI + KS test (always) and an Evidently report (if installed)."""
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import DATA_PATH, MODEL_DIR, REPORT_DIR
from src.features import NUMERIC, build_features


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(np.clip(cur, edges[0], edges[-1]), edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    out = {}
    for col in NUMERIC:
        p = psi(reference[col].to_numpy(float), current[col].to_numpy(float))
        ks = ks_2samp(reference[col], current[col])
        out[col] = {"psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
                    "ks_pvalue": float(ks.pvalue),
                    "status": "ALERT" if p > 0.25 else "WARN" if p > 0.1 else "OK"}
    out["_overall_alert"] = any(v["status"] == "ALERT" for k, v in out.items() if not k.startswith("_"))
    return out


def evidently_html(reference: pd.DataFrame, current: pd.DataFrame, path) -> bool:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        try:  # newer evidently API
            from evidently import Report
            from evidently.presets import DataDriftPreset
        except ImportError:
            return False
    try:
        rep = Report(metrics=[DataDriftPreset()])
        result = rep.run(reference_data=reference, current_data=current)
        (result or rep).save_html(str(path))
        return True
    except Exception as exc:
        print("Evidently report failed:", exc)
        return False


def main():
    ref = pd.read_csv(MODEL_DIR / "reference_sample.csv")
    df = pd.read_csv(DATA_PATH).sort_values("timestamp")
    current = build_features(df.sample(10000, random_state=7)).reset_index(drop=True)
    # simulate drift for demo: amounts inflate and risk scores shift
    drifted = current.copy()
    drifted["log_amount"] += 0.8
    drifted["device_risk_score"] = np.clip(drifted["device_risk_score"] + 0.15, 0, 1)

    for name, cur in {"no_drift": current, "simulated_drift": drifted}.items():
        rep = drift_report(ref, cur)
        with open(REPORT_DIR / f"drift_{name}.json", "w") as f:
            json.dump(rep, f, indent=2)
        print(name, "-> overall alert:", rep["_overall_alert"])
    if evidently_html(ref, drifted, REPORT_DIR / "evidently_drift.html"):
        print("Evidently report saved to reports/evidently_drift.html")


if __name__ == "__main__":
    main()
