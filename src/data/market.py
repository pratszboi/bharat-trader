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
