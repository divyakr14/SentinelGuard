"""SHAP explainability (PSD2 / audit-friendly reason codes)."""
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    shap = None

REASON_TEXT = {
    "log_amount": "Unusually high transaction amount",
    "device_risk_score": "High device risk score",
    "ip_risk_score": "High IP risk score",
    "is_night": "Transaction at an unusual hour",
    "hour": "Transaction hour",
    "risk_product": "Combined device and IP risk is high",
    "high_risk_country": "Transaction from a high-risk country",
}


class Explainer:
    def __init__(self, model):
        self.model = model
        self.explainer = shap.TreeExplainer(model) if shap is not None else None

    def top_reasons(self, X: pd.DataFrame, k: int = 3):
        """Return the top-k contributing features for the first row of X."""
        if self.explainer is None:
            return self._fallback(X, k)
        values = self.explainer.shap_values(X)
        if isinstance(values, list):      # older shap returns [class0, class1]
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        row = values[0]
        order = np.argsort(-np.abs(row))[:k]
        return [{
            "feature": X.columns[i],
            "reason": REASON_TEXT.get(X.columns[i], X.columns[i].replace("_", " ")),
            "value": float(X.iloc[0, i]),
            "shap_value": float(row[i]),
            "direction": "increases risk" if row[i] > 0 else "decreases risk",
        } for i in order]

    def _fallback(self, X, k):
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return []
        order = np.argsort(-imp)[:k]
        return [{"feature": X.columns[i], "reason": REASON_TEXT.get(X.columns[i], X.columns[i]),
                 "value": float(X.iloc[0, i]), "shap_value": float(imp[i]),
                 "direction": "global importance (SHAP not installed)"} for i in order]


def save_global_importance(model, X_sample: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if shap is None:
        raise RuntimeError("shap not installed")
    values = shap.TreeExplainer(model).shap_values(X_sample)
    if isinstance(values, list):
        values = values[1]
    shap.summary_plot(values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
