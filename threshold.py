"""Cost-sensitive threshold optimisation."""
import json

import numpy as np

from config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, TARGET_FPR, TARGET_RECALL


def optimise_threshold(y_true, proba, cost_fn: float = COST_FALSE_NEGATIVE,
                       cost_fp: float = COST_FALSE_POSITIVE, max_fpr: float = TARGET_FPR,
                       min_recall: float = TARGET_RECALL) -> dict:
    """Pick the threshold minimising expected cost, subject to FPR <= max_fpr.

    If no threshold meets both targets, fall back to the lowest-cost threshold
    satisfying the FPR cap, then to the unconstrained minimum.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    n_pos = max(int(y_true.sum()), 1)
    n_neg = max(int((1 - y_true).sum()), 1)

    best = None
    candidates = []
    for t in np.unique(np.quantile(proba, np.linspace(0.5, 0.9999, 400))):
        pred = proba >= t
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = n_pos - tp
        recall, fpr = tp / n_pos, fp / n_neg
        cost = fn * cost_fn + fp * cost_fp
        candidates.append({"threshold": float(t), "cost": float(cost), "recall": recall, "fpr": fpr})

    feasible = [c for c in candidates if c["fpr"] <= max_fpr and c["recall"] >= min_recall]
    if not feasible:
        feasible = [c for c in candidates if c["fpr"] <= max_fpr] or candidates
    best = min(feasible, key=lambda c: c["cost"])
    best["meets_targets"] = bool(best["fpr"] <= max_fpr and best["recall"] >= min_recall)
    return best


def save_threshold(result: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def load_threshold(path, default: float = 0.5) -> float:
    try:
        with open(path) as f:
            return float(json.load(f)["threshold"])
    except Exception:
        return default
