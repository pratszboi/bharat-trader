"""Risk guards — pure deterministic functions.

- regime(): NIFTY vs SMA50 + India VIX + NIFTY ADX/DI
  → NORMAL / CAUTIOUS / NO_NEW_BUYS (graduated, not binary)
- size_position(): ATR-based sizing, capped at max_position_pct & cash
- kill_switch(): day P&L <= -daily_loss_limit_pct → flatten + lock
"""
from __future__ import annotations

import pandas as pd


def regime(nifty_close: pd.Series | None, vix: float | None,
           cfg: dict, nifty_adx: float | None = None,
           nifty_plus_di: float | None = None,
           nifty_minus_di: float | None = None) -> dict:
    """Market regime for new buys. Never raises.

    Graduated (v3): NIFTY below SMA50 no longer hard-blocks everything.
    A *confirmed* downtrend (weak breadth of trend: ADX>=25 with -DI>+DI,
    or stressed VIX) still blocks; a soft/indecisive dip below SMA50 only
    demands caution (half size + higher buy bar, enforced by the caller).
    """
    out = {"regime": "NORMAL", "vix": vix, "nifty_above_sma50": None,
           "nifty_adx": nifty_adx,
           "reason": "no data — defaulting to CAUTIOUS"}
    try:
        r = cfg.get("risk", {})
        vix_th = float(r.get("vix_threshold", 20.0))
        vix_hard = float(r.get("vix_hard_threshold", 28.0))
        adx_trend = float(r.get("adx_trend_threshold", 25.0))
        above = None
        if nifty_close is not None and len(nifty_close) >= 50:
            s50 = float(nifty_close.rolling(50).mean().iloc[-1])
            last = float(nifty_close.iloc[-1])
            above = last > s50
        out["nifty_above_sma50"] = above

        strong_down = (
            nifty_adx is not None and nifty_plus_di is not None
            and nifty_minus_di is not None
            and nifty_adx >= adx_trend
            and nifty_minus_di > nifty_plus_di
        )

        if vix is not None and vix >= vix_hard:
            out.update(regime="NO_NEW_BUYS",
                       reason=f"India VIX {vix:.1f} ≥ {vix_hard} — extreme fear")
        elif above is False:
            if (vix is not None and vix >= vix_th) or strong_down:
                out.update(
                    regime="NO_NEW_BUYS",
                    reason=("NIFTY below SMA50 — confirmed downtrend "
                            f"(VIX {vix}, ADX {nifty_adx})"))
            else:
                out.update(
                    regime="CAUTIOUS",
                    reason=("NIFTY below SMA50 but downtrend weak — "
                            "half size, higher buy bar"))
        elif vix is not None and vix >= vix_th:
            out.update(regime="CAUTIOUS",
                       reason=f"India VIX {vix:.1f} ≥ {vix_th} — half size")
        elif above is True:
            out.update(regime="NORMAL",
                       reason="NIFTY above SMA50, VIX calm")
        else:
            out.update(regime="CAUTIOUS",
                       reason="insufficient index data — half size")
        return out
    except Exception:
        out.update(regime="CAUTIOUS", reason="regime check failed")
        return out


def size_position(cash: float, price: float, atr: float,
                  portfolio_value: float, cfg: dict,
                  half: bool = False) -> int:
    """ATR-based share count. Returns 0 when no sane size exists."""
    try:
        r = cfg.get("risk", {})
        max_pct = float(r.get("max_position_pct", 0.20))
        risk_pct = float(r.get("risk_per_trade_pct", 0.01))
        mult = float(r.get("atr_stop_mult", 2.0))
        if price <= 0 or atr <= 0 or portfolio_value <= 0 or cash <= 0:
            return 0
        risk_amt = risk_pct * portfolio_value * (0.5 if half else 1.0)
        qty_risk = int(risk_amt / (mult * atr))
        qty_cap = int((max_pct * portfolio_value * (0.5 if half else 1.0)) / price)
        qty_cash = int((cash * 0.98) / price)
        return max(0, min(qty_risk, qty_cap, qty_cash))
    except Exception:
        return 0


def kill_switch(day_pnl_pct: float | None, cfg: dict) -> bool:
    """True when the daily loss limit is breached."""
    try:
        if day_pnl_pct is None:
            return False
        return day_pnl_pct <= -float(cfg.get("risk", {})
                                     .get("daily_loss_limit_pct", 0.03))
    except Exception:
        return False


def avg_turnover(df, n: int = 20) -> float:
    """Mean daily turnover (close × volume) over the last `n` bars.

    Used as the liquidity filter for NEW buys: paper fills ignore
    slippage, so names with tiny turnover look deceptively tradable.
    Returns 0.0 on any data problem (fails closed → ticker is skipped).
    """
    try:
        c = df["Close"].astype(float).iloc[-n:]
        v = df["Volume"].astype(float).iloc[-n:]
        return float((c * v).mean())
    except Exception:
        return 0.0
