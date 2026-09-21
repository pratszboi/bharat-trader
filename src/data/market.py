"""Market data access via yfinance. Every call is failure-safe: on any
network/parse error the function returns an empty DataFrame / {} instead
of raising, so one bad ticker can never crash a run."""
from __future__ import annotations

import pandas as pd
import yfinance as yf


def _flat_ohlc(df: pd.DataFrame) -> pd.DataFrame | None:
    """Normalize yfinance output to flat Open/High/Low/Close/Volume columns."""
    if df is None or df.empty:
        return None
    # Drop MultiIndex (happens on some yfinance versions even for 1 ticker)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    colmap = {str(c).strip().lower(): c for c in df.columns}
    need = {"open": "Open", "high": "High", "low": "Low", "close": "Close",
            "volume": "Volume"}
    out = {}
    for low, canon in need.items():
        if low in colmap:
            out[canon] = pd.to_numeric(df[colmap[low]], errors="coerce")
    if "Close" not in out:
        return None
    norm = pd.DataFrame(out, index=df.index)
    norm.index = pd.to_datetime(norm.index)
    norm = norm.dropna(subset=["Close"])
    return norm if not norm.empty else None


def fetch_daily(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Daily OHLCV for a ticker. Empty DataFrame on failure."""
    try:
        df = yf.download(ticker, period=period, progress=False,
                         auto_adjust=False, threads=False)
        norm = _flat_ohlc(df)
        return norm if norm is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def fetch_info(ticker: str) -> dict:
    """Fundamental fields via yfinance .info. {} on failure."""
    try:
        info = yf.Ticker(ticker).info
        return dict(info) if isinstance(info, dict) else {}
    except Exception:
        return {}


def latest_close(df: pd.DataFrame) -> float | None:
    if df is None or df.empty:
        return None
    try:
        return float(df["Close"].iloc[-1])
    except Exception:
        return None


def latest_date_str(df: pd.DataFrame) -> str | None:
    if df is None or df.empty:
        return None
    try:
        return pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
    except Exception:
        return None


def _extract_batch_ticker(batch: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Pull one ticker's OHLC out of a yfinance batch-download frame.

    Handles the layouts yfinance emits across versions:
      MultiIndex (ticker, field)  — group_by='ticker'
      MultiIndex (field, ticker)  — group_by='column' (recent default)
      flat columns               — single-ticker batch
    Returns an empty DataFrame when the ticker has no data.
    """
    try:
        if batch is None or batch.empty:
            return pd.DataFrame()
        cols = batch.columns
        if isinstance(cols, pd.MultiIndex):
            lvl0 = [str(c) for c in cols.get_level_values(0)]
            lvl1 = [str(c) for c in cols.get_level_values(1)]
            if ticker in lvl0:                      # (ticker, field)
                sub = batch[ticker]
            elif ticker in lvl1:                    # (field, ticker)
                sub = batch.xs(ticker, level=1, axis=1)
            else:
                return pd.DataFrame()
        else:
            sub = batch
        norm = _flat_ohlc(sub)
        return norm if norm is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def fetch_batch(tickers: list[str], period: str = "10y",
                fallback_period: str = "5y") -> tuple[dict, dict]:
    """ONE yfinance download for many tickers (threads enabled).

    Tickers that come back empty on the long period are retried once with
    ``fallback_period`` (newer listings sometimes fail on long periods even
    though their shorter history exists). Returns ``(data, meta)`` where
    data is {ticker: normalized OHLC DataFrame} and meta carries
    {"fallback_used": [tickers]}. Tickers with no usable data map to an
    empty DataFrame — never raises.
    """
    meta: dict = {"fallback_used": []}
    out: dict[str, pd.DataFrame] = {}
    try:
        tickers = [t for t in dict.fromkeys(tickers or []) if t]
        if not tickers:
            return out, meta
        batch = yf.download(tickers, period=period,
                            progress=False, auto_adjust=True, threads=True,
                            group_by="column")
        for t in tickers:
            out[t] = _extract_batch_ticker(batch, t)
        missing = [t for t in tickers
                   if out[t] is None or getattr(out[t], "empty", True)]
        if missing and fallback_period and fallback_period != period:
            try:
                fb = yf.download(missing, period=fallback_period,
                                 progress=False, auto_adjust=True,
                                 threads=True, group_by="column")
                for t in missing:
                    alt = _extract_batch_ticker(fb, t)
                    if alt is not None and not getattr(alt, "empty", True):
                        out[t] = alt
                        meta["fallback_used"].append(t)
            except Exception:
                pass
        return out, meta
    except Exception:
        return {t: pd.DataFrame() for t in (tickers or [])}, meta
