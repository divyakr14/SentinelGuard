"""AWS Lambda handler (container image). Model is baked into the image or pulled from S3."""
import json
import os
import time
from datetime import datetime

import boto3  # noqa: F401  (available in Lambda runtime)
import joblib
import pandas as pd

from src.features import build_features

_MODEL = None
_THRESHOLD = 0.5


def _load():
    global _MODEL, _THRESHOLD
    if _MODEL is not None:
        return
    bucket, key = os.environ.get("MODEL_BUCKET"), os.environ.get("MODEL_KEY", "model.joblib")
    path = "/tmp/model.joblib"
    if bucket:
        boto3.client("s3").download_file(bucket, key, path)
        try:
            boto3.client("s3").download_file(bucket, "threshold.json", "/tmp/threshold.json")
            _THRESHOLD = float(json.load(open("/tmp/threshold.json"))["threshold"])
        except Exception:
            pass
    else:
        path = os.environ.get("MODEL_PATH", "models/model.joblib")
        try:
            _THRESHOLD = float(json.load(open("models/threshold.json"))["threshold"])
        except Exception:
            pass
    _MODEL = joblib.load(path)


def handler(event, context=None):
    start = time.perf_counter()
    _load()
    body = event.get("body", event)
    if isinstance(body, str):
        body = json.loads(body)
    body.setdefault("timestamp", datetime.utcnow().isoformat())
    X = build_features(pd.DataFrame([body]))
    proba = float(_MODEL.predict_proba(X)[0, 1])
    result = {"fraud_probability": round(proba, 5), "threshold": _THRESHOLD,
              "decision": "FLAG" if proba >= _THRESHOLD else "APPROVE",
              "latency_ms": round((time.perf_counter() - start) * 1000, 2)}
    return {"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": json.dumps(result)}
