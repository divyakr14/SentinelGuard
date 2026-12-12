"""Central configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "transactions.csv"
MODEL_PATH = MODEL_DIR / "model.joblib"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"
METRICS_PATH = REPORT_DIR / "metrics.json"

RANDOM_STATE = 42
N_ROWS = 200_000
FRAUD_RATE = 0.008          # < 1% of all transactions

# Business costs for threshold optimisation
COST_FALSE_NEGATIVE = 500.0  # average loss on a missed fraud
COST_FALSE_POSITIVE = 5.0    # manual review + customer friction

# Performance targets from the brief
TARGET_RECALL = 0.80
TARGET_FPR = 0.05
TARGET_LATENCY_MS = 100
