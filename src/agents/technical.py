"""Technical analysis in pure pandas (no TA-Lib).

Sub-score model (documented, fixed — part of the deterministic core):
  trend      ±40 : price vs SMA50 and EMA20 vs SMA50
  rsi        ±20 : RSI(14) bands
  macd       ±15 : MACD histogram sign
  volatility -10 : ATR/Close > 5% penalty
Total clamped to [-100, +100].
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=1).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0.0)
    loss = -d.clip(upper=0.0)
    ag = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    al = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = ag / al.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(),
                    (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _f(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def analyze(df: pd.DataFrame) -> dict:
    """Return indicators + sub-scores. Safe on short/gappy data."""
    res = {"score": 0.0, "reasons": [], "ok": False}
    try:
        if df is None or df.empty or len(df) < 60:
            res["reasons"].append("insufficient price history (<60 bars)")
            return res
        close = df["Close"].astype(float)
        last = _f(close.iloc[-1])
        if last <= 0:
            return res

        s50 = _f(sma(close, 50).iloc[-1])
        e20 = _f(ema(close, 20).iloc[-1])
        r = _f(rsi(close).iloc[-1], 50.0)
        _, _, hist = macd(close)
        mh = _f(hist.iloc[-1])
        a = _f(atr(df).iloc[-1])
        chg20 = (last / _f(close.iloc[-21], last) - 1.0) * 100.0

        score, reasons = 0.0, []

        # trend ±40
        if s50 > 0:
            if last > s50 and e20 > s50:
                score += 40; reasons.append("uptrend: price & EMA20 above SMA50")
            elif last < s50 and e20 < s50:
                score -= 40; reasons.append("downtrend: price & EMA20 below SMA50")
            elif last > s50:
                score += 20; reasons.append("price above SMA50")
            else:
                score -= 20; reasons.append("price below SMA50")

        # rsi ±20
        if r > 70:
            score -= 20; reasons.append(f"RSI {r:.0f} overbought")
        elif r < 30:
            score -= 20; reasons.append(f"RSI {r:.0f} oversold")
        elif 45 <= r <= 65:
            score += 20; reasons.append(f"RSI {r:.0f} healthy momentum zone")
        else:
            reasons.append(f"RSI {r:.0f} neutral")

        # macd ±15
        if mh > 0:
            score += 15; reasons.append("MACD histogram positive")
        else:
            score -= 15; reasons.append("MACD histogram negative")

        # volatility penalty
        if a > 0 and last > 0 and a / last > 0.05:
            score -= 10; reasons.append(f"high volatility (ATR {a/last*100:.1f}% of price)")

        res.update({
            "score": round(max(-100.0, min(100.0, score)), 1),
            "reasons": reasons, "ok": True,
            "close": round(last, 2), "sma50": round(s50, 2),
            "ema20": round(e20, 2), "rsi": round(r, 1),
            "macd_hist": round(mh, 3), "atr": round(a, 2),
            "chg20d_pct": round(chg20, 1),
        })
        return res
    except Exception:
        res["reasons"].append("technical computation failed")
        return res
