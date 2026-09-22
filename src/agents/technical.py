"""Technical analysis in pure pandas (no TA-Lib).

Sub-score model (documented, fixed — part of the deterministic core):
  trend      ±30 : price vs SMA50 and EMA20 vs SMA50
  supertrend ±15 : Supertrend(10,3) direction
  adx        ±10 : ADX(14) trend strength × DI direction (±0 in chop)
  rsi        ±15 : RSI(14) bands
  macd       ±10 : MACD histogram sign
  stoch       ±5 : Stochastic %K/%D cross timing
  cmf        ±10 : Chaikin Money Flow(20) volume pressure
  bollinger   ±5 : Bollinger %B(20,2) overextension
  volatility -10 : ATR/Close > 5% penalty
Total clamped to [-100, +100].

Also computed (informational / risk use, not scored):
  rvol(20), 52-week-high distance, bandwidth percentile (squeeze flag),
  Chandelier(22,3) trailing-stop level.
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


def _wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (used by ATR/ADX/DI)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def adx_dmi(df: pd.DataFrame, n: int = 14):
    """Return (adx, plus_di, minus_di) Series. Wilder's DMI, no lookahead."""
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    up = h.diff()
    dn = -l.diff()
    dm_plus = up.where((up > dn) & (up > 0), 0.0)
    dm_minus = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(),
                    (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_s = _wilder(tr, n).replace(0.0, np.nan)
    plus_di = 100.0 * _wilder(dm_plus, n) / atr_s
    minus_di = 100.0 * _wilder(dm_minus, n) / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / \
        (plus_di + minus_di).replace(0.0, np.nan)
    adx = _wilder(dx, n)
    return adx, plus_di, minus_di


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0):
    """Return (direction, line) Series. direction: +1 bullish, -1 bearish.

    Computed on bar close only (no repaint): the band ratchets and flips
    only when a close crosses it.
    """
    h = df["High"].astype(float).to_numpy()
    l = df["Low"].astype(float).to_numpy()
    c = df["Close"].astype(float).to_numpy()
    tr = np.maximum.reduce([
        h - l,
        np.abs(h - np.roll(c, 1)),
        np.abs(l - np.roll(c, 1)),
    ])
    tr[0] = h[0] - l[0]
    # Wilder ATR via pandas for consistency with atr()
    atr_s = pd.Series(tr).ewm(alpha=1.0 / n, adjust=False,
                               min_periods=1).mean().to_numpy()
    hl2 = (h + l) / 2.0
    upper = hl2 + mult * atr_s
    lower = hl2 - mult * atr_s
    direction = np.ones(len(c))
    final_upper = upper.copy()
    final_lower = lower.copy()
    for i in range(1, len(c)):
        # Classic Supertrend band logic: a band only moves in the favorable
        # direction, or snaps to the basic band once price crossed the
        # previous final band (this keeps the inactive band tracking price
        # instead of getting stuck at a stale value).
        if upper[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper[i]
        else:
            final_upper[i] = final_upper[i - 1]
        if lower[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower[i]
        else:
            final_lower[i] = final_lower[i - 1]
        if c[i] > final_upper[i - 1]:
            direction[i] = 1
        elif c[i] < final_lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
    line = np.where(direction == 1, final_lower, final_upper)
    idx = df.index
    return (pd.Series(direction, index=idx).astype(int),
            pd.Series(line, index=idx))


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Chaikin Money Flow: volume-weighted close location, in [-1, +1]."""
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    v = df["Volume"].astype(float).fillna(0.0)
    rng = (h - l).replace(0.0, np.nan)
    mfm = (((c - l) - (h - c)) / rng).fillna(0.0)
    mfv = mfm * v
    return mfv.rolling(n, min_periods=1).sum() / \
        v.rolling(n, min_periods=1).sum().replace(0.0, np.nan)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    """Return (%B, bandwidth) Series. %B in [0,1] inside the bands."""
    mid = close.rolling(n, min_periods=1).mean()
    sd = close.rolling(n, min_periods=1).std(ddof=0).fillna(0.0)
    upper = mid + k * sd
    lower = mid - k * sd
    width = (upper - lower).replace(0.0, np.nan)
    pct_b = (close - lower) / width
    bandwidth = (upper - lower) / mid.replace(0.0, np.nan)
    return pct_b, bandwidth


def stochastic(df: pd.DataFrame, k: int = 14, d: int = 3):
    """Slow stochastic: (%K, %D) in [0, 100]."""
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    ll = l.rolling(k, min_periods=1).min()
    hh = h.rolling(k, min_periods=1).max()
    rng = (hh - ll).replace(0.0, np.nan)
    pct_k = 100.0 * (c - ll) / rng
    slow_k = pct_k.rolling(d, min_periods=1).mean()
    pct_d = slow_k.rolling(d, min_periods=1).mean()
    return slow_k, pct_d


def rvol(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Relative volume: today's volume / n-day average."""
    v = df["Volume"].astype(float).fillna(0.0)
    avg = v.rolling(n, min_periods=1).mean().replace(0.0, np.nan)
    return (v / avg).fillna(1.0)


def chandelier(df: pd.DataFrame, n: int = 22, mult: float = 3.0) -> pd.Series:
    """Chandelier Exit long stop: highest high(n) − mult×ATR(n), ratchets up."""
    h = df["High"].astype(float)
    stop = h.rolling(n, min_periods=1).max() - mult * atr(df, n)
    # ratchet: stop never moves down
    return stop.cummax()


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

        # v3 indicators
        adx_s, pdi_s, mdi_s = adx_dmi(df)
        adx_v = _f(adx_s.iloc[-1])
        pdi_v = _f(pdi_s.iloc[-1], 50.0)
        mdi_v = _f(mdi_s.iloc[-1], 50.0)
        st_dir_s, st_line_s = supertrend(df)
        st_dir = int(st_dir_s.iloc[-1]) if len(st_dir_s) else 1
        st_line = _f(st_line_s.iloc[-1])
        cmf_v = _f(cmf(df).iloc[-1])
        pctb_s, bw_s = bollinger(close)
        pctb = _f(pctb_s.iloc[-1], 0.5)
        bw = _f(bw_s.iloc[-1])
        bw_hist = bw_s.dropna()
        bw_pct = float((bw_hist <= bw).mean() * 100.0) if len(bw_hist) else 50.0
        sk_s, sd_s = stochastic(df)
        sk = _f(sk_s.iloc[-1], 50.0)
        sd_ = _f(sd_s.iloc[-1], 50.0)
        sk_prev = _f(sk_s.iloc[-2], 50.0) if len(sk_s) > 1 else sk
        sd_prev = _f(sd_s.iloc[-2], 50.0) if len(sd_s) > 1 else sd_
        rv = _f(rvol(df).iloc[-1], 1.0)
        hi252 = _f(close.rolling(252, min_periods=1).max().iloc[-1], last)
        dist_52wh = (last / hi252 - 1.0) * 100.0 if hi252 > 0 else 0.0
        ch_stop = _f(chandelier(df).iloc[-1])

        score, reasons = 0.0, []

        # trend ±30 (SMA50 / EMA20 structure)
        if s50 > 0:
            if last > s50 and e20 > s50:
                score += 30; reasons.append("uptrend: price & EMA20 above SMA50")
            elif last < s50 and e20 < s50:
                score -= 30; reasons.append("downtrend: price & EMA20 below SMA50")
            elif last > s50:
                score += 15; reasons.append("price above SMA50")
            else:
                score -= 15; reasons.append("price below SMA50")

        # supertrend ±15 (ATR-trailing trend state)
        if st_dir == 1:
            score += 15; reasons.append("Supertrend bullish")
        else:
            score -= 15; reasons.append("Supertrend bearish")

        # adx ±10 (trend strength × direction; silent in chop)
        if adx_v >= 25.0:
            if pdi_v > mdi_v:
                score += 10; reasons.append(f"ADX {adx_v:.0f} strong uptrend")
            else:
                score -= 10; reasons.append(f"ADX {adx_v:.0f} strong downtrend")
        elif adx_v < 20.0:
            reasons.append(f"ADX {adx_v:.0f} choppy — no trend vote")

        # rsi ±15
        if r > 70:
            score -= 15; reasons.append(f"RSI {r:.0f} overbought")
        elif r < 30:
            score -= 15; reasons.append(f"RSI {r:.0f} oversold")
        elif 55 <= r <= 70:
            score += 15; reasons.append(f"RSI {r:.0f} strong momentum zone")
        elif 45 <= r < 55:
            score += 5; reasons.append(f"RSI {r:.0f} neutral-firm")
        else:
            reasons.append(f"RSI {r:.0f} soft")

        # macd ±10
        if mh > 0:
            score += 10; reasons.append("MACD histogram positive")
        else:
            score -= 10; reasons.append("MACD histogram negative")

        # stochastic ±5 (pullback timing inside trend)
        if sk_prev < sd_prev and sk >= sd_ and sk < 30 and st_dir == 1:
            score += 5; reasons.append("Stochastic bullish cross from oversold")
        elif sk_prev > sd_prev and sk <= sd_ and sk > 70 and st_dir == -1:
            score -= 5; reasons.append("Stochastic bearish cross from overbought")

        # cmf ±10 (volume pressure)
        if cmf_v > 0.05:
            score += min(10.0, cmf_v * 40.0)
            reasons.append(f"CMF {cmf_v:+.2f} accumulation")
        elif cmf_v < -0.05:
            score += max(-10.0, cmf_v * 40.0)
            reasons.append(f"CMF {cmf_v:+.2f} distribution")

        # bollinger %B ±5 (overextension; fade only, never chase)
        if pctb > 1.0:
            score -= 5; reasons.append("%B above band — overextended")
        elif pctb < 0.0:
            score += 5; reasons.append("%B below band — washed out")
        if bw_pct < 20.0:
            reasons.append(f"volatility squeeze (bandwidth {bw_pct:.0f}th %ile)")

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
            "adx": round(adx_v, 1), "plus_di": round(pdi_v, 1),
            "minus_di": round(mdi_v, 1),
            "supertrend_dir": st_dir, "supertrend_line": round(st_line, 2),
            "cmf": round(cmf_v, 3), "bollinger_pctb": round(pctb, 2),
            "bandwidth_pctile": round(bw_pct, 1),
            "stoch_k": round(sk, 1), "stoch_d": round(sd_, 1),
            "rvol": round(rv, 2), "dist_52wh_pct": round(dist_52wh, 1),
            "chandelier_stop": round(ch_stop, 2),
        })
        return res
    except Exception:
        res["reasons"].append("technical computation failed")
        return res
