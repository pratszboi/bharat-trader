"""Deterministic weighted scorer — the heart of the decision core.

Fixed weights (also in config/settings.yaml):
    technical   0.35
    fundamental 0.30
    news        0.20
    event       0.15   ("last time X happened" bias from event_study)

Each agent emits a score in [-100, +100]; the composite is the weighted
sum, also in [-100, +100], plus a human-readable reasons list.
The LLM advisor may add commentary, but this score is what the order
path uses. Nothing here is random: same inputs → same score.
"""
from __future__ import annotations

WEIGHTS = {"technical": 0.35, "fundamental": 0.30, "news": 0.20, "event": 0.15}


def _clamp(x: float) -> float:
    try:
        return max(-100.0, min(100.0, float(x)))
    except Exception:
        return 0.0


def combine(tech: dict, fund: dict, news: dict, event: dict,
            weights: dict | None = None) -> dict:
    """Merge agent outputs into a composite score + reasons."""
    w = weights or WEIGHTS
    try:
        parts = {
            "technical": _clamp((tech or {}).get("score", 0.0)),
            "fundamental": _clamp((fund or {}).get("score", 0.0)),
            "news": _clamp((news or {}).get("score", 0.0)),
            "event": _clamp((event or {}).get("bias", 0.0)),
        }
        total_w = sum(w.get(k, 0.0) for k in parts) or 1.0
        score = sum(parts[k] * w.get(k, 0.0) for k in parts) / total_w

        reasons: list[str] = []
        for k in ("technical", "fundamental", "news"):
            src = {"technical": tech, "fundamental": fund, "news": news}[k]
            tag = f"[{k} {parts[k]:+.0f}]"
            sub = (src or {}).get("reasons", []) or []
            reasons.append(tag + " " + (sub[0] if sub else "no signal"))
        ev_note = (event or {}).get("note", "")
        if ev_note:
            reasons.append(f"[event {parts['event']:+.0f}] {ev_note}")

        return {"score": round(score, 1), "parts": parts, "reasons": reasons}
    except Exception:
        return {"score": 0.0, "parts": {}, "reasons": ["scorer failed"]}


def label(score: float, buy_th: float = 30.0,
          sell_th: float = -25.0) -> str:
    """Deterministic action label from the composite score."""
    try:
        if score >= buy_th:
            return "BUY"
        if score <= sell_th:
            return "SELL"
        return "HOLD"
    except Exception:
        return "HOLD"
