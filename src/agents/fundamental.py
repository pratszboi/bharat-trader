"""Fundamental analysis from yfinance .info fields.

Every field access is .get()-guarded; missing data scores 0 with a note
instead of crashing. Honest caveat: yfinance's coverage of Indian stocks is
patchy — returnOnEquity, debtToEquity and growth fields are often absent for
NSE listings, in which case those components stay neutral.

Base bands (absolute, documented):
  P/E:        <15 → +20 | 15–25 → +10 | 25–40 → 0 | >40 → −20
  ROE:        >18% → +25 | 12–18% → +15 | 8–12% → +5 | <8% → −10
  margins:    >15% → +15 | 8–15% → +8 | <0 → −15
  D/E:        <0.5 → +10 | >2 → −15
  earnings growth YoY >15% → +10 ; dividend yield >2% → +5

Sector lens (optional sector_tag): the metrics that matter most for the
stock's sector (see src/agents/sector.py SECTOR_LENS) get their positive
contributions boosted ×1.5, so e.g. a bank is judged more on ROE/P/B and an
IT firm more on margins/growth. Missing lens metrics stay neutral.
Total clamped to [-100, +100].
"""
from __future__ import annotations

import math

from .sector import lens_for

# yfinance info field → (metric key used by SECTOR_LENS)
_FIELD_METRIC = {
    "trailingPE": "priceToEarnings",
    "returnOnEquity": "returnOnEquity",
    "priceToBook": "priceToBook",
    "profitMargins": "profitMargins",
    "debtToEquity": "debtToEquity",
    "earningsGrowth": "revenueGrowth",
    "revenueGrowth": "revenueGrowth",
    "dividendYield": "dividendYield",
}

# Map SECTOR_LENS metric names onto the fields above (lens uses a couple of
# aliases like "priceToEarnings" which we don't score directly).
_LENS_ALIAS = {
    "priceToEarnings": "trailingPE",
    "returnOnEquity": "returnOnEquity",
    "priceToBook": "priceToBook",
    "profitMargins": "profitMargins",
    "debtToEquity": "debtToEquity",
    "revenueGrowth": "earningsGrowth",  # growth proxy, whichever exists
    "dividendYield": "dividendYield",
}


def _num(info: dict, key: str):
    try:
        v = info.get(key)
        if v is None:
            return None
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def analyze(info: dict, sector_tag: str | None = None) -> dict:
    res = {"score": 0.0, "reasons": [], "ok": False,
           "name": "", "sector": "", "lens_applied": None}
    try:
        info = info or {}
        res["name"] = str(info.get("longName") or info.get("shortName") or "")
        res["sector"] = str(info.get("sector") or "")

        contrib: dict[str, float] = {}  # field -> points, for lens boosting
        score, reasons = 0.0, []

        def add(field: str, pts: float, note: str):
            contrib[field] = contrib.get(field, 0.0) + pts
            reasons.append(note)

        pe = _num(info, "trailingPE")
        if pe is None:
            reasons.append("P/E unavailable")
        elif pe < 15:
            add("trailingPE", 20, f"P/E {pe:.1f} cheap")
        elif pe < 25:
            add("trailingPE", 10, f"P/E {pe:.1f} reasonable")
        elif pe < 40:
            reasons.append(f"P/E {pe:.1f} rich")
        else:
            add("trailingPE", -20, f"P/E {pe:.1f} expensive")

        roe = _num(info, "returnOnEquity")
        if roe is None:
            reasons.append("ROE unavailable")
        elif roe > 0.18:
            add("returnOnEquity", 25, f"ROE {roe*100:.0f}% excellent")
        elif roe > 0.12:
            add("returnOnEquity", 15, f"ROE {roe*100:.0f}% good")
        elif roe > 0.08:
            add("returnOnEquity", 5, f"ROE {roe*100:.0f}% okay")
        else:
            add("returnOnEquity", -10, f"ROE {roe*100:.0f}% weak")

        pm = _num(info, "profitMargins")
        if pm is not None:
            if pm > 0.15:
                add("profitMargins", 15, f"margins {pm*100:.0f}% strong")
            elif pm > 0.08:
                add("profitMargins", 8, f"margins {pm*100:.0f}% decent")
            elif pm < 0:
                add("profitMargins", -15, "loss-making")

        de = _num(info, "debtToEquity")
        if de is not None:
            if de < 0.5:
                add("debtToEquity", 10, "low leverage")
            elif de > 2.0:
                add("debtToEquity", -15, f"D/E {de:.1f} high")

        eg = _num(info, "earningsGrowth") or _num(info, "revenueGrowth")
        if eg is not None and eg > 0.15:
            add("earningsGrowth", 10, f"growth {eg*100:.0f}% YoY")

        dy = _num(info, "dividendYield")
        if dy is not None and dy > 0.02:
            add("dividendYield", 5, f"dividend yield {dy*100:.1f}%")

        score = sum(contrib.values())

        # ── sector lens: boost the metrics that matter for this sector ──
        lens = lens_for(sector_tag) if sector_tag else {}
        lens_metrics = lens.get("metrics", []) or []
        if lens_metrics:
            boosted = []
            bonus = 0.0
            for m in lens_metrics:
                field = _LENS_ALIAS.get(m)
                pts = contrib.get(field, 0.0) if field else 0.0
                if pts > 0:
                    b = pts * 0.5  # ×1.5 total emphasis on this metric
                    bonus += b
                    boosted.append(m)
            if boosted:
                score += bonus
                res["lens_applied"] = (
                    f"{sector_tag} lens: extra weight on "
                    f"{', '.join(boosted)} (+{bonus:.0f})")
                reasons.append(res["lens_applied"])

        if not reasons:
            reasons.append("no fundamental data available")
        res.update({"score": round(max(-100.0, min(100.0, score)), 1),
                    "reasons": reasons, "ok": True})
        return res
    except Exception:
        res["reasons"].append("fundamental computation failed")
        return res
