"""Sector-aware layer — compare each stock against its own sector peers.

For every ticker we compute, from the shared batch price data:
  sector_relative_strength: ticker 6M return − median 6M return of fellow
      universe members carrying the same sector tag
  sector_momentum: median 3M return of those sector peers
      → "tailwind" (≥ +5%), "headwind" (≤ −5%), else "neutral"

SECTOR_LENS tells the fundamental agent which metrics matter most for each
sector (a bank lives or dies on ROE/P/B; an IT firm on margins/growth) and
gives sector-specific news query terms. All fundamental field reads are
.get()-guarded — missing data scores neutral, never crashes.

Score 0–100 (fixed, documented): base 50
  relative strength: +clamp(rs × 500, −25, +25)   (5% outperformance → +25)
  sector momentum:   tailwind +15 | headwind −15
Clamped to [0, 100]; the scorer converts to ±100 via (x−50)×2 and applies it
as a ±20 tilt on the fundamental part.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTOR_LENS: dict[str, dict] = {
    "Banking": {
        "metrics": ["returnOnEquity", "priceToBook", "profitMargins"],
        "emphasis": "asset quality and return on equity; watch NPA commentary",
        "news_terms": ["RBI", "NPA", "credit growth"],
    },
    "Financials": {
        "metrics": ["returnOnEquity", "priceToBook", "profitMargins"],
        "emphasis": "ROE and book-value growth; rate-cycle sensitivity",
        "news_terms": ["RBI", "credit growth", "AUM"],
    },
    "Insurance": {
        "metrics": ["returnOnEquity", "profitMargins", "revenueGrowth"],
        "emphasis": "premium growth and persistency; embedded value",
        "news_terms": ["IRDAI", "premium growth"],
    },
    "IT": {
        "metrics": ["profitMargins", "revenueGrowth", "returnOnEquity"],
        "emphasis": "margins and deal wins; USD revenue sensitivity",
        "news_terms": ["deal win", "US recession", "guidance"],
    },
    "Pharma": {
        "metrics": ["profitMargins", "returnOnEquity", "revenueGrowth"],
        "emphasis": "US generics pricing and pipeline; regulatory risk",
        "news_terms": ["USFDA", "approval", "drug price"],
    },
    "Auto": {
        "metrics": ["profitMargins", "returnOnEquity", "revenueGrowth"],
        "emphasis": "volumes and margin recovery; EV transition",
        "news_terms": ["sales volume", "EV", "waiting period"],
    },
    "FMCG": {
        "metrics": ["profitMargins", "returnOnEquity", "revenueGrowth"],
        "emphasis": "volume growth and pricing power; rural demand",
        "news_terms": ["volume growth", "rural demand", "input cost"],
    },
    "Energy": {
        "metrics": ["priceToBook", "profitMargins", "dividendYield"],
        "emphasis": "commodity cycle and capex discipline; dividends",
        "news_terms": ["crude oil", "tariff", "capex"],
    },
    "Metals": {
        "metrics": ["priceToBook", "profitMargins", "debtToEquity"],
        "emphasis": "steel/metal price cycle; leverage in downturns",
        "news_terms": ["steel price", "China demand", "royalty"],
    },
    "Cement": {
        "metrics": ["priceToBook", "profitMargins", "returnOnEquity"],
        "emphasis": "realization per tonne and regional demand",
        "news_terms": ["cement price", "infrastructure", "capacity"],
    },
    "Telecom": {
        "metrics": ["profitMargins", "revenueGrowth", "debtToEquity"],
        "emphasis": "ARPU growth and subscriber adds; leverage",
        "news_terms": ["ARPU", "spectrum", "subscriber"],
    },
    "Realty": {
        "metrics": ["priceToBook", "profitMargins", "debtToEquity"],
        "emphasis": "pre-sales growth and balance-sheet strength",
        "news_terms": ["pre-sales", "launch", "RERA"],
    },
    "Chemicals": {
        "metrics": ["profitMargins", "returnOnEquity", "revenueGrowth"],
        "emphasis": "specialty mix and China competition",
        "news_terms": ["China dumping", "specialty chemical"],
    },
    "Consumer Durables": {
        "metrics": ["profitMargins", "returnOnEquity", "revenueGrowth"],
        "emphasis": "festive demand and premiumization",
        "news_terms": ["festive demand", "market share"],
    },
    "Industrials": {
        "metrics": ["returnOnEquity", "profitMargins", "revenueGrowth"],
        "emphasis": "order book and execution; capex cycle",
        "news_terms": ["order win", "capex", "defence order"],
    },
    "Conglomerate": {
        "metrics": ["returnOnEquity", "profitMargins", "debtToEquity"],
        "emphasis": "sum-of-parts; watch leverage across businesses",
        "news_terms": ["fundraise", "demerger"],
    },
    "Infrastructure": {
        "metrics": ["profitMargins", "debtToEquity", "revenueGrowth"],
        "emphasis": "execution and debt; government capex push",
        "news_terms": ["order win", "toll", "port cargo"],
    },
    "Services": {
        "metrics": ["profitMargins", "returnOnEquity", "revenueGrowth"],
        "emphasis": "unit economics and demand recovery",
        "news_terms": ["passenger growth", "load factor"],
    },
    "Retail": {
        "metrics": ["profitMargins", "revenueGrowth", "returnOnEquity"],
        "emphasis": "same-store sales growth and store expansion",
        "news_terms": ["same-store sales", "store adds"],
    },
}


def lens_for(sector_tag: str) -> dict:
    """SECTOR_LENS entry for a tag, {} when unknown. Never raises."""
    try:
        return dict(SECTOR_LENS.get(str(sector_tag or ""), {}) or {})
    except Exception:
        return {}


def sector_news_terms(sector_tag: str) -> list[str]:
    """Extra query keywords for the news search. Never raises."""
    try:
        return list(lens_for(sector_tag).get("news_terms", []) or [])
    except Exception:
        return []


def _ret_6m(df: pd.DataFrame, months: int) -> float | None:
    """Total return over ~months*21 trading days. None when too short."""
    try:
        c = df["Close"].astype(float).dropna()
        n = months * 21
        if len(c) < n + 5:
            return None
        p0, p1 = float(c.iloc[-n]), float(c.iloc[-1])
        if p0 <= 0:
            return None
        return p1 / p0 - 1.0
    except Exception:
        return None


def analyze(ticker: str, sector_tag: str,
            prices: dict[str, pd.DataFrame],
            sectors: dict[str, str]) -> dict:
    """Sector-relative score for one ticker.

    prices: {ticker: OHLC df} (the shared batch download).
    sectors: {ticker: sector_tag} for the whole universe.
    Returns {"score": 0–100, "facts": {...}, "reasons": [...]}. Never raises.
    """
    res = {"score": 50.0, "facts": {"sector": sector_tag or "unknown",
                                   "n_peers": 0},
           "reasons": [], "ok": False}
    try:
        tag = str(sector_tag or "")
        peers = [t for t, s in (sectors or {}).items()
                 if s == tag and t != ticker
                 and isinstance(prices.get(t), pd.DataFrame)
                 and not prices[t].empty]
        mine = prices.get(ticker)
        my6 = _ret_6m(mine, 6) if isinstance(mine, pd.DataFrame) else None

        peer6 = [r for r in (_ret_6m(prices[p], 6) for p in peers)
                 if r is not None]
        peer3 = [r for r in (_ret_6m(prices[p], 3) for p in peers)
                 if r is not None]

        facts = dict(res["facts"])
        facts["n_peers"] = len(peer6)
        med6 = float(np.median(peer6)) if peer6 else None
        med3 = float(np.median(peer3)) if peer3 else None
        facts["sector_6m_median_pct"] = (round(med6 * 100, 1)
                                         if med6 is not None else None)
        facts["sector_3m_median_pct"] = (round(med3 * 100, 1)
                                         if med3 is not None else None)
        facts["ticker_6m_pct"] = (round(my6 * 100, 1)
                                  if my6 is not None else None)

        rs = (my6 - med6) if (my6 is not None and med6 is not None) else None
        facts["relative_strength_6m_pct"] = (round(rs * 100, 1)
                                             if rs is not None else None)

        if med3 is None:
            mom_flag = "unknown"
        elif med3 >= 0.05:
            mom_flag = "tailwind"
        elif med3 <= -0.05:
            mom_flag = "headwind"
        else:
            mom_flag = "neutral"
        facts["sector_momentum"] = mom_flag

        lens = lens_for(tag)
        if lens.get("emphasis"):
            facts["lens"] = lens["emphasis"]

        score, reasons = 50.0, []
        if rs is not None:
            tilt = max(-25.0, min(25.0, rs * 500.0))
            score += tilt
            if rs >= 0.02:
                reasons.append(f"outperforming sector by {rs*100:+.1f}% over 6M")
            elif rs <= -0.02:
                reasons.append(f"lagging sector by {rs*100:+.1f}% over 6M")
            else:
                reasons.append("moving with its sector")
        else:
            reasons.append("insufficient sector peer data")

        if mom_flag == "tailwind":
            score += 15
            reasons.append(f"sector tailwind ({med3*100:+.1f}% median 3M)")
        elif mom_flag == "headwind":
            score -= 15
            reasons.append(f"sector headwind ({med3*100:+.1f}% median 3M)")

        res.update({"score": round(max(0.0, min(100.0, score)), 1),
                    "facts": facts, "reasons": reasons, "ok": True})
        return res
    except Exception:
        res["reasons"].append("sector analysis failed")
        return res
