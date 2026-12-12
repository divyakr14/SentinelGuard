"""FastAPI real-time scoring service with SHAP reason codes and Prometheus metrics."""
import time
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from config import MODEL_PATH, THRESHOLD_PATH
from src.data_generator import COUNTRIES, MERCHANT_CATEGORIES, TRANSACTION_TYPES
from src.explain import Explainer
from src.features import build_features
from src.threshold import load_threshold

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
    PROM = True
except ImportError:
    PROM = False

app = FastAPI(title="SentinelGuard Fraud API", version="1.0.0")

_state = {}


class Transaction(BaseModel):
    amount: float = Field(..., gt=0)
    timestamp: Optional[str] = None
    transaction_type: str = Field("card_not_present")
    merchant_category: str = Field("other")
    country: str = Field("US")
    device_risk_score: float = Field(..., ge=0, le=1)
    ip_risk_score: float = Field(..., ge=0, le=1)
    explain: bool = True


if PROM:
    REQS = Counter("fraud_requests_total", "Scored transactions", ["decision"])
    LAT = Histogram("fraud_inference_latency_seconds", "Scoring latency",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
    SCORE = Histogram("fraud_score", "Fraud probability distribution",
                      buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99))
    THR = Gauge("fraud_threshold", "Decision threshold in use")


@app.on_event("startup")
def load():
    if not MODEL_PATH.exists():
        print("WARNING: model not found - run `python -m src.train_xgb` first")
        return
    _state["model"] = joblib.load(MODEL_PATH)
    _state["threshold"] = load_threshold(THRESHOLD_PATH)
    try:
        _state["explainer"] = Explainer(_state["model"])
    except Exception as exc:
        print("Explainer unavailable:", exc)
    if PROM:
        THR.set(_state["threshold"])


@app.get("/health")
def health():
    return {"status": "ok" if "model" in _state else "model_not_loaded",
            "threshold": _state.get("threshold")}


@app.get("/schema")
def schema():
    return {"transaction_types": TRANSACTION_TYPES, "merchant_categories": MERCHANT_CATEGORIES,
            "countries": COUNTRIES}


@app.post("/score")
def score(tx: Transaction):
    if "model" not in _state:
        raise HTTPException(503, "Model not loaded")
    start = time.perf_counter()
    row = tx.model_dump()
    row["timestamp"] = row["timestamp"] or datetime.utcnow().isoformat()
    X = build_features(pd.DataFrame([row]))
    proba = float(_state["model"].predict_proba(X)[0, 1])
    flagged = proba >= _state["threshold"]
    result = {"fraud_probability": round(proba, 5), "threshold": _state["threshold"],
              "decision": "FLAG" if flagged else "APPROVE",
              "risk_level": "HIGH" if proba >= 0.8 else "MEDIUM" if flagged else "LOW"}
    if tx.explain and "explainer" in _state:
        result["reasons"] = _state["explainer"].top_reasons(X, k=3)
    latency = time.perf_counter() - start
    result["latency_ms"] = round(latency * 1000, 2)
    if PROM:
        REQS.labels(result["decision"]).inc()
        LAT.observe(latency)
        SCORE.observe(proba)
    return result


@app.get("/metrics")
def metrics():
    if not PROM:
        raise HTTPException(501, "prometheus_client not installed")
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
