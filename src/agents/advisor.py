"""LLM advisor — advisory only, NEVER in the order path.

For each top-ranked candidate we ask the LLM for a second opinion in
strict JSON: {"action": BUY|SELL|HOLD, "confidence": 0..1, "rationale": str}.
The verdict is schema-validated; on ANY failure (no keys, rate limit,
bad JSON, schema mismatch) we fall back to the deterministic rule-based
label from scorer.label(). The run never depends on the LLM.
"""
from __future__ import annotations

from . import scorer as _scorer

SCHEMA_HINT = ('Respond with ONLY a JSON object: '
                '{"action": "BUY"|"SELL"|"HOLD", '
                '"confidence": <0.0-1.0>, '
                '"rationale": "<=280 chars"}')


def _rule_based(score: float, buy_th: float, sell_th: float) -> dict:
    action = _scorer.label(score, buy_th, sell_th)
    conf = 0.65 if action != "HOLD" else 0.5
    return {"action": action, "confidence": conf,
            "rationale": f"rule-based: composite score {score:+.0f}",
            "source": "rule"}


def advise(ticker: str, name: str, score_info: dict, llm_client,
           buy_th: float = 30.0, sell_th: float = -25.0) -> dict:
    """Return an advisory verdict dict. Never raises."""
    try:
        score = float(score_info.get("score", 0.0))
    except Exception:
        score = 0.0
    fallback = _rule_based(score, buy_th, sell_th)

    try:
        if llm_client is None or not llm_client.available():
            return fallback
        parts = score_info.get("parts", {})
        reasons = score_info.get("reasons", [])[:6]
        prompt = (
            f"You are a cautious equity analyst for Indian markets (NSE). "
            f"Stock: {ticker} ({name}). Composite signal score: {score:+.1f}/100 "
            f"(BUY>={buy_th}, SELL<={sell_th}). "
            f"Sub-scores: technical {parts.get('technical', 0):+.0f}, "
            f"10y-history {parts.get('longterm', 0):+.0f}, "
            f"fundamental {parts.get('fundamental', 0):+.0f} "
            f"(sector-adjusted), news {parts.get('news', 0):+.0f}, "
            f"event-history {parts.get('event', 0):+.0f}. "
            f"Key reasons: {'; '.join(reasons)}. "
            f"Give a second-opinion verdict. Be conservative; prefer HOLD when "
            f"signals conflict. {SCHEMA_HINT}"
        )
        data = llm_client.complete_json(prompt)
        if not isinstance(data, dict):
            return fallback
        action = str(data.get("action", "")).upper()
        if action not in ("BUY", "SELL", "HOLD"):
            return fallback
        try:
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
        except Exception:
            conf = 0.5
        rationale = str(data.get("rationale", ""))[:280] or fallback["rationale"]
        return {"action": action, "confidence": round(conf, 2),
                "rationale": rationale, "source": "llm"}
    except Exception:
        return fallback
