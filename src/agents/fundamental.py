"""Fundamental analysis from yfinance .info fields.

Every field access is .get()-guarded; missing data scores 0 with a note
instead of crashing. Bands are absolute (documented below) because we
have no sector medians in v1.

  P/E:        <15 → +20 | 15–25 → +10 | 25–40 → 0 | >40 → −20
  ROE:        >18% → +25 | 12–18% → +15 | 8–12% → +5 | <8% → −10
  margins:    >15% → +15 | 8–15% → +8 | <0 → −15
  D/E:        <0.5 → +10 | >2 → −15
  earnings growth YoY >15% → +10 ; dividend yield >2% → +5
Total clamped to [-100, +100].
"""
from __future__ import annotations

import math


def _num(info: dict, key: str):
    try:
        v = info.get(key)
        if v is None:
            return None
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def analyze(info: dict) -> dict:
    res = {"score": 0.0, "reasons": [], "ok": False,
           "name": "", "sector": ""}
    try:
        info = info or {}
        res["name"] = str(info.get("longName") or info.get("shortName") or "")
        res["sector"] = str(info.get("sector") or "")
        score, reasons = 0.0, []

        pe = _num(info, "trailingPE")
        if pe is None:
            reasons.append("P/E unavailable")
        elif pe < 15:
            score += 20; reasons.append(f"P/E {pe:.1f} cheap")
        elif pe < 25:
            score += 10; reasons.append(f"P/E {pe:.1f} reasonable")
        elif pe < 40:
            reasons.append(f"P/E {pe:.1f} rich")
        else:
            score -= 20; reasons.append(f"P/E {pe:.1f} expensive")

        roe = _num(info, "returnOnEquity")
        if roe is None:
            reasons.append("ROE unavailable")
        elif roe > 0.18:
            score += 25; reasons.append(f"ROE {roe*100:.0f}% excellent")
        elif roe > 0.12:
            score += 15; reasons.append(f"ROE {roe*100:.0f}% good")
        elif roe > 0.08:
            score += 5; reasons.append(f"ROE {roe*100:.0f}% okay")
        else:
            score -= 10; reasons.append(f"ROE {roe*100:.0f}% weak")

        pm = _num(info, "profitMargins")
        if pm is not None:
            if pm > 0.15:
                score += 15; reasons.append(f"margins {pm*100:.0f}% strong")
            elif pm > 0.08:
                score += 8; reasons.append(f"margins {pm*100:.0f}% decent")
            elif pm < 0:
                score -= 15; reasons.append("loss-making")

        de = _num(info, "debtToEquity")
        if de is not None:
            if de < 0.5:
                score += 10; reasons.append("low leverage")
            elif de > 2.0:
                score -= 15; reasons.append(f"D/E {de:.1f} high")

        eg = _num(info, "earningsGrowth") or _num(info, "revenueGrowth")
        if eg is not None and eg > 0.15:
            score += 10; reasons.append(f"growth {eg*100:.0f}% YoY")

        dy = _num(info, "dividendYield")
        if dy is not None and dy > 0.02:
            score += 5; reasons.append(f"dividend yield {dy*100:.1f}%")

        if not reasons:
            reasons.append("no fundamental data available")
        res.update({"score": round(max(-100.0, min(100.0, score)), 1),
                    "reasons": reasons, "ok": True})
        return res
    except Exception:
        res["reasons"].append("fundamental computation failed")
        return res
