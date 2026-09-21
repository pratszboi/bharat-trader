"""News/sentiment agent — fully deterministic.

Lexicon counts positive vs negative phrases across allowlisted headlines
(primary Indian outlets vs secondary get a 1.5× weight). Also flags
"material" headlines that the event-study module should track.

score = 100 * (pos - neg) / max(1, pos + neg), clamped to [-100, +100].
"""
from __future__ import annotations

import re

POSITIVE = [
    "upgrade", "beats", "surge", "record", "growth", "profit", "expands",
    "approval", "order win", "bonus", "dividend", "buyback", "merger",
    "rally", "bullish", "outperform", "soars", "jumps", "all-time high",
    "strong results", "expansion", "deal wins",
]
NEGATIVE = [
    "downgrade", "misses", "plunge", "falls", "loss", "probe", "fine",
    "penalty", "fraud", "scam", "ban", "selloff", "bearish", "cut",
    "warning", "lawsuit", "default", "slumps", "tumbles", "crash",
    "weak results", "resigns", "fraud",
]


def _hits(text: str, phrases: list[str]) -> int:
    t = text.lower()
    return sum(1 for p in phrases if re.search(r"\b" + re.escape(p) + r"\b", t))


def analyze(headlines: list[dict]) -> dict:
    res = {"score": 0.0, "reasons": [], "n": 0, "pos": 0, "neg": 0,
           "material": [], "top": []}
    try:
        if not headlines:
            res["reasons"].append("no allowlisted headlines found")
            return res
        pos = neg = 0
        material = []
        for h in headlines:
            title = str(h.get("title", ""))
            w = 1.5 if h.get("tier") == "primary" else 1.0
            p, q = _hits(title, POSITIVE), _hits(title, NEGATIVE)
            pos += p * w
            neg += q * w
            if p + q > 0:
                material.append(h)
        denom = max(1.0, pos + neg)
        score = 100.0 * (pos - neg) / denom
        res.update({
            "score": round(max(-100.0, min(100.0, score)), 1),
            "n": len(headlines), "pos": round(pos, 1), "neg": round(neg, 1),
            "material": material[:6],
            "top": [str(h.get("title", "")) for h in headlines[:3]],
            "reasons": [
                f"{len(headlines)} headlines: {pos:.0f} bullish vs {neg:.0f} bearish signals"
            ],
        })
        return res
    except Exception:
        res["reasons"].append("news scoring failed")
        return res
