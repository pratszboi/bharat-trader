"""Deterministic weighted scorer — the heart of the decision core.

v2 weights (also in config/settings.yaml):
    technical   0.30
    longterm    0.15   (10-year statistical memory, 0–100 scale)
    fundamental 0.20   (sector-adjusted: ±20 tilt from the sector score)
    news        0.15
    event       0.20   ("last time X happened" bias from event_study)

Sub-score scales: technical/fundamental/news/event are ±100; longterm and
sector are 0–100 and converted via (x − 50) × 2. The sector score tilts the
fundamental part by up to ±20 points ("sector lens": a stock beating its
sector peers lifts its fundamental read, lagging drags it).

Composite is in [-100, +100] with a human-readable reasons list. The LLM
advisor may add commentary, but this score is what the order path uses.
Nothing here is random: same inputs → same score.
"""
from __future__ import annotations

WEIGHTS = {"technical": 0.30, "longterm": 0.15, "fundamental": 0.20,
           "news": 0.15, "event": 0.20}

_SECTOR_TILT_MAX = 20.0  # sector score can tilt fundamental by ±20


def _clamp(x: float) -> float:
    try:
        return max(-100.0, min(100.0, float(x)))
    except Exception:
        return 0.0


def _to_signed(x) -> float:
    """Convert a 0–100 scale score to ±100. Missing → 0 (neutral)."""
    try:
        if x is None:
            return 0.0
        return _clamp((float(x) - 50.0) * 2.0)
    except Exception:
        return 0.0


def combine(tech: dict, longterm: dict, fund: dict, news: dict,
            event: dict, sector: dict | None = None,
            weights: dict | None = None) -> dict:
    """Merge agent outputs into a composite score + reasons."""
    w = weights or WEIGHTS
    try:
        parts = {
            "technical": _clamp((tech or {}).get("score", 0.0)),
            "longterm": _to_signed((longterm or {}).get("score")),
            "fundamental": _clamp((fund or {}).get("score", 0.0)),
            "news": _clamp((news or {}).get("score", 0.0)),
            "event": _clamp((event or {}).get("bias", 0.0)),
        }
        sector_note = ""
        if sector:
            tilt = _to_signed(sector.get("score")) / 100.0 * _SECTOR_TILT_MAX
            parts["fundamental"] = _clamp(parts["fundamental"] + tilt)
            facts = sector.get("facts", {}) or {}
            rs = facts.get("relative_strength_6m_pct")
            mom = facts.get("sector_momentum", "?")
            sector_note = (f"sector tilt {tilt:+.0f} "
                           f"(vs peers {rs if rs is not None else '?'}%, "
                           f"momentum {mom})")

        total_w = sum(w.get(k, 0.0) for k in parts) or 1.0
        score = sum(parts[k] * w.get(k, 0.0) for k in parts) / total_w

        reasons: list[str] = []
        srcs = {"technical": tech, "longterm": longterm,
                "fundamental": fund, "news": news}
        for k in ("technical", "longterm", "fundamental", "news"):
            src = srcs[k]
            tag = f"[{k} {parts[k]:+.0f}]"
            sub = (src or {}).get("reasons", []) or []
            reasons.append(tag + " " + (sub[0] if sub else "no signal"))
        if sector_note:
            reasons.append(f"[sector] {sector_note}")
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
