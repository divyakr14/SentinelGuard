"""Streamlit analyst dashboard: live scoring, alert queue, model performance, drift."""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

from config import DATA_PATH, METRICS_PATH, MODEL_PATH, REPORT_DIR, THRESHOLD_PATH
from src.data_generator import COUNTRIES, MERCHANT_CATEGORIES, TRANSACTION_TYPES
from src.explain import Explainer
from src.features import build_features
from src.threshold import load_threshold

st.set_page_config(page_title="SentinelGuard", page_icon="shield", layout="wide")
st.title("SentinelGuard - Fraud Intelligence Dashboard")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None, 0.5
    model = joblib.load(MODEL_PATH)
    try:
        expl = Explainer(model)
    except Exception:
        expl = None
    return model, expl, load_threshold(THRESHOLD_PATH)


@st.cache_data
def load_data(n=20000):
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH).sort_values("timestamp").tail(n).reset_index(drop=True)


model, explainer, threshold = load_model()
if model is None:
    st.error("No trained model found. Run `python -m src.data_generator` then `python -m src.train_xgb`.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Score a transaction", "Analyst alert queue", "Model performance", "Drift"])

with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input("Amount", 1.0, 100000.0, 950.0)
    ttype = c1.selectbox("Transaction type", TRANSACTION_TYPES, index=1)
    merch = c1.selectbox("Merchant category", MERCHANT_CATEGORIES, index=3)
    country = c2.selectbox("Country", COUNTRIES, index=5)
    dev = c2.slider("Device risk score", 0.0, 1.0, 0.8)
    ip = c2.slider("IP risk score", 0.0, 1.0, 0.7)
    hour = c2.slider("Hour of day", 0, 23, 2)
    if st.button("Score", type="primary"):
        row = pd.DataFrame([{"timestamp": f"2025-03-10 {hour:02d}:00:00", "amount": amount,
                             "transaction_type": ttype, "merchant_category": merch, "country": country,
                             "device_risk_score": dev, "ip_risk_score": ip}])
        X = build_features(row)
        p = float(model.predict_proba(X)[0, 1])
        st.metric("Fraud probability", f"{p:.1%}", delta="FLAG" if p >= threshold else "APPROVE",
                  delta_color="inverse")
        if explainer:
            st.subheader("Why?")
            st.dataframe(pd.DataFrame(explainer.top_reasons(X, 5))[["reason", "value", "shap_value", "direction"]])

with tab2:
    data = load_data()
    if data is None:
        st.warning("Generate data first.")
    else:
        thr = st.slider("Alert threshold", 0.01, 0.99, float(threshold))
        scored = data.copy()
        scored["fraud_probability"] = model.predict_proba(build_features(data))[:, 1]
        alerts = scored[scored.fraud_probability >= thr].sort_values("fraud_probability", ascending=False)
        a, b, c = st.columns(3)
        a.metric("Transactions", f"{len(scored):,}")
        b.metric("Alerts", f"{len(alerts):,}")
        c.metric("Precision of alerts", f"{alerts.is_fraud.mean():.1%}" if len(alerts) else "n/a")
        st.dataframe(alerts.head(200)[["transaction_id", "timestamp", "amount", "transaction_type",
                                        "merchant_category", "country", "device_risk_score",
                                        "ip_risk_score", "fraud_probability", "is_fraud"]])
        st.download_button("Export alerts (CSV)", alerts.to_csv(index=False), "alerts.csv")

with tab3:
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        t = m["test"]
        cols = st.columns(4)
        cols[0].metric("Recall", f"{t['recall']:.1%}")
        cols[1].metric("False positive rate", f"{t['false_positive_rate']:.2%}")
        cols[2].metric("PR-AUC", f"{t['pr_auc']:.3f}")
        cols[3].metric("Threshold", f"{t['threshold']:.3f}")
        st.json(m)
    img = REPORT_DIR / "shap_summary.png"
    if img.exists():
        st.image(str(img), caption="Global SHAP feature importance")

with tab4:
    for name in ("no_drift", "simulated_drift"):
        p = REPORT_DIR / f"drift_{name}.json"
        if p.exists():
            st.subheader(name)
            rep = json.loads(p.read_text())
            st.dataframe(pd.DataFrame({k: v for k, v in rep.items() if not k.startswith("_")}).T)
    if not any((REPORT_DIR / f"drift_{n}.json").exists() for n in ("no_drift", "simulated_drift")):
        st.info("Run `python -m src.drift` to generate drift reports.")
