"""10-year statistical memory — long-horizon per-ticker statistics.

This is NOT machine learning and nothing is "trained". It is a fixed set of
descriptive statistics computed over up to 10 years of daily prices, so the
scorer can prefer stocks with durable compounding, shallow drawdowns and a
long-run uptrend over flash-in-the-pan momentum.

Metrics (all NaN-guarded, pure pandas/numpy):
  cagr_pct            compound annual growth rate since earliest bar
  ann_vol_pct         annualized volatility of daily returns
  max_drawdown_pct    worst peak-to-trough fall
  dist_ath_pct        (last / all-time-high − 1) — how far below the peak
  vs_200dma_pct       (last / SMA200 − 1)
  pos_year_frac       fraction of calendar years with a positive return
  trend_slope_pos     sign of the log-price linear trend slope

Score 0–100 (documented, fixed):
  CAGR:        >15 → +25 | 10–15 → +15 | 5–10 → +8 | 0–5 → 0 | <0 → −15
  dist from ATH: within −10% → +15 | −25% → +5 | −50% → −5 | worse → −15
  vs 200DMA:   above → +10 | below → −10
  positive years: >0.70 → +15 | 0.50–0.70 → +8 | <0.40 → −10
  trend slope: positive → +10 | negative → −10
  max drawdown: <30% → +10 | 30–50% → 0 | >50% → −10
  volatility:  annualized vol >40% → −10
Base 50, clamped to [0, 100]. The scorer converts to ±100 via (x−50)×2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _f(x, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _max_drawdown(close: pd.Series) -> float:
    """Worst peak-to-trough fall as a positive fraction (0.30 = 30%)."""
    try:
        c = close.dropna()
        if len(c) < 2:
            return float("nan")
        peak = c.cummax()
        dd = (c / peak - 1.0).min()
        return abs(float(dd))
    except Exception:
        return float("nan")


def _pos_year_frac(close: pd.Series) -> float:
    """Fraction of full calendar years with a positive total return."""
    try:
        c = close.dropna()
        if len(c) < 252:
            return float("nan")
        yearly = c.resample("YE").last().pct_change().dropna()
        # ignore the possibly-partial first/last year edges
        yearly = yearly.iloc[1:-1] if len(yearly) > 2 else yearly
        if len(yearly) == 0:
            return float("nan")
        return float((yearly > 0).mean())
    except Exception:
        return float("nan")


def _trend_slope_pos(close: pd.Series) -> bool | None:
    """True if the log-price linear trend slopes up over the whole span."""
    try:
        c = close.dropna()
        if len(c) < 252:
            return None
        y = np.log(c.values)
        x = np.arange(len(y), dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        return slope > 0
    except Exception:
        return None


def analyze(df: pd.DataFrame) -> dict:
    """Return {"score": 0–100, "facts": {...}, "reasons": [...]}. Never raises."""
    res = {"score": 50.0, "facts": {}, "reasons": [],
           "ok": False}
    try:
        if df is None or df.empty or len(df) < 252:
            res["reasons"].append("insufficient history (<1y) for longterm memory")
            return res
        close = df["Close"].astype(float).dropna()
        if len(close) < 252:
            res["reasons"].append("insufficient history (<1y) for longterm memory")
            return res

        last = _f(close.iloc[-1])
        first = _f(close.iloc[0])
        years = max(1.0, len(close) / 252.0)
        cagr = (last / first) ** (1.0 / years) - 1.0 \
            if first > 0 and last > 0 else float("nan")

        rets = close.pct_change().dropna()
        ann_vol = float(rets.std() * np.sqrt(252.0)) if len(rets) > 10 else float("nan")
        mdd = _max_drawdown(close)
        ath = float(close.max())
        dist_ath = (last / ath - 1.0) * 100.0 if ath > 0 else float("nan")
        sma200 = float(close.rolling(200, min_periods=200).mean().iloc[-1])
        vs_200 = (last / sma200 - 1.0) * 100.0 if sma200 > 0 else float("nan")
        pyf = _pos_year_frac(close)
        slope_up = _trend_slope_pos(close)

        facts = {
            "years": round(years, 1),
            "cagr_pct": round(cagr * 100, 1) if np.isfinite(cagr) else None,
            "ann_vol_pct": round(ann_vol * 100, 1) if np.isfinite(ann_vol) else None,
            "max_drawdown_pct": round(mdd * 100, 1) if np.isfinite(mdd) else None,
            "dist_ath_pct": round(dist_ath, 1) if np.isfinite(dist_ath) else None,
            "vs_200dma_pct": round(vs_200, 1) if np.isfinite(vs_200) else None,
            "pos_year_frac": round(pyf, 2) if np.isfinite(pyf) else None,
            "trend_slope_up": slope_up,
        }

        score, reasons = 50.0, []

        if np.isfinite(cagr):
            if cagr > 0.15:
                score += 25; reasons.append(f"10y CAGR {cagr*100:.0f}% — strong compounder")
            elif cagr > 0.10:
                score += 15; reasons.append(f"10y CAGR {cagr*100:.0f}% — solid")
            elif cagr > 0.05:
                score += 8; reasons.append(f"10y CAGR {cagr*100:.0f}% — modest")
            elif cagr < 0:
                score -= 15; reasons.append(f"10y CAGR {cagr*100:.0f}% — wealth destroyer")

        if np.isfinite(dist_ath):
            if dist_ath > -10:
                score += 15; reasons.append("near all-time high — proven winner")
            elif dist_ath > -25:
                score += 5; reasons.append(f"{dist_ath:.0f}% below ATH")
            elif dist_ath > -50:
                score -= 5; reasons.append(f"{dist_ath:.0f}% below ATH — deep hole")
            else:
                score -= 15; reasons.append(f"{dist_ath:.0f}% below ATH — broken chart")

        if np.isfinite(vs_200):
            if vs_200 >= 0:
                score += 10; reasons.append("above 200DMA — long-term uptrend intact")
            else:
                score -= 10; reasons.append("below 200DMA — long-term downtrend")

        if np.isfinite(pyf):
            if pyf > 0.70:
                score += 15; reasons.append(f"positive in {pyf*100:.0f}% of years")
            elif pyf >= 0.50:
                score += 8; reasons.append(f"positive in {pyf*100:.0f}% of years")
            elif pyf < 0.40:
                score -= 10; reasons.append(f"positive in only {pyf*100:.0f}% of years")

        if slope_up is True:
            score += 10; reasons.append("decade-long log-price trend slopes up")
        elif slope_up is False:
            score -= 10; reasons.append("decade-long log-price trend slopes down")

        if np.isfinite(mdd):
            if mdd < 0.30:
                score += 10; reasons.append(f"max drawdown {mdd*100:.0f}% — shallow")
            elif mdd > 0.50:
                score -= 10; reasons.append(f"max drawdown {mdd*100:.0f}% — brutal")

        if np.isfinite(ann_vol) and ann_vol > 0.40:
            score -= 10; reasons.append(f"very volatile ({ann_vol*100:.0f}% annualized)")

        if not reasons:
            reasons.append("no longterm signal")
        res.update({"score": round(max(0.0, min(100.0, score)), 1),
                    "facts": facts, "reasons": reasons, "ok": True})
        return res
    except Exception:
        res["reasons"].append("longterm computation failed")
        return res
