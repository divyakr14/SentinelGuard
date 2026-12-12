"""SOTA: lightweight multi-agent fraud system with specialised agents.

Agents: TransactionAgent (supervised model), IdentityAgent (device/IP/geo signals),
MuleAccountAgent (graph-style heuristics: many users per device / velocity).
A coordinator aggregates verdicts. Swap any agent for an LLM- or GNN-backed one.
"""
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Verdict:
    agent: str
    risk: float
    reasons: List[str] = field(default_factory=list)


class TransactionAgent:
    def __init__(self, model_proba_fn):
        self.fn = model_proba_fn

    def assess(self, tx: Dict, ctx: Dict) -> Verdict:
        p = float(self.fn(tx))
        return Verdict("transaction", p, [f"model probability {p:.2f}"])


class IdentityAgent:
    def assess(self, tx: Dict, ctx: Dict) -> Verdict:
        r, why = 0.0, []
        if tx["device_risk_score"] > 0.7:
            r += 0.5; why.append("high device risk")
        if tx["ip_risk_score"] > 0.7:
            r += 0.3; why.append("high IP risk")
        if tx.get("country") in {"NG", "RU"} and ctx.get("home_country") not in {"NG", "RU"}:
            r += 0.2; why.append("unusual country for customer")
        return Verdict("identity", min(r, 1.0), why)


class MuleAccountAgent:
    def assess(self, tx: Dict, ctx: Dict) -> Verdict:
        users_on_device = ctx.get("users_on_device", 1)
        velocity = ctx.get("tx_last_hour", 0)
        r = min(1.0, 0.1 * max(users_on_device - 3, 0) + 0.05 * max(velocity - 5, 0))
        why = []
        if users_on_device > 3:
            why.append(f"{users_on_device} accounts share this device")
        if velocity > 5:
            why.append(f"{velocity} transactions in the last hour")
        return Verdict("mule_account", r, why)


class Coordinator:
    def __init__(self, agents, weights=None, flag_at: float = 0.5):
        self.agents, self.weights, self.flag_at = agents, weights or [1.0] * len(agents), flag_at

    def decide(self, tx: Dict, ctx: Dict | None = None) -> Dict:
        ctx = ctx or {}
        verdicts = [a.assess(tx, ctx) for a in self.agents]
        score = max(sum(w * v.risk for w, v in zip(self.weights, verdicts)) / sum(self.weights),
                    max(v.risk for v in verdicts) * 0.9)
        return {"risk": round(score, 3), "decision": "FLAG" if score >= self.flag_at else "APPROVE",
                "verdicts": [v.__dict__ for v in verdicts]}


if __name__ == "__main__":
    coord = Coordinator([TransactionAgent(lambda t: 0.4), IdentityAgent(), MuleAccountAgent()])
    print(coord.decide({"device_risk_score": 0.9, "ip_risk_score": 0.8, "country": "NG"},
                       {"home_country": "US", "users_on_device": 8, "tx_last_hour": 9}))
