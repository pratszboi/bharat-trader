"""Tests for risk guards."""
import numpy as np
import pandas as pd

from src.risk import guards

CFG = {"risk": {"max_positions": 5, "max_position_pct": 0.20,
                "daily_loss_limit_pct": 0.03, "atr_stop_mult": 2.0,
                "risk_per_trade_pct": 0.01, "vix_threshold": 20.0,
                "vix_hard_threshold": 28.0}}


def _uptrend():
    return pd.Series(np.linspace(100, 130, 80))


def _downtrend():
    return pd.Series(np.linspace(130, 100, 80))


def test_regime_normal():
    r = guards.regime(_uptrend(), 14.0, CFG)
    assert r["regime"] == "NORMAL"
    assert r["nifty_above_sma50"] is True


def test_regime_cautious_on_high_vix():
    r = guards.regime(_uptrend(), 22.0, CFG)
    assert r["regime"] == "CAUTIOUS"


def test_regime_blocked_on_extreme_vix():
    r = guards.regime(_uptrend(), 30.0, CFG)
    assert r["regime"] == "NO_NEW_BUYS"


def test_regime_cautious_in_soft_downtrend():
    # NIFTY below SMA50, calm VIX, weak trend → graduated to CAUTIOUS
    r = guards.regime(_downtrend(), 14.0, CFG,
                      nifty_adx=15.0, nifty_plus_di=20.0, nifty_minus_di=22.0)
    assert r["regime"] == "CAUTIOUS"
    assert "half size" in r["reason"]


def test_regime_blocked_in_confirmed_downtrend():
    # NIFTY below SMA50 with strong -DI trend → still blocked
    r = guards.regime(_downtrend(), 14.0, CFG,
                      nifty_adx=32.0, nifty_plus_di=15.0, nifty_minus_di=30.0)
    assert r["regime"] == "NO_NEW_BUYS"


def test_regime_blocked_in_downtrend_with_high_vix():
    r = guards.regime(_downtrend(), 22.0, CFG,
                      nifty_adx=15.0, nifty_plus_di=20.0, nifty_minus_di=22.0)
    assert r["regime"] == "NO_NEW_BUYS"


def test_regime_backward_compatible_without_adx():
    # old call signature keeps old behavior
    r = guards.regime(_uptrend(), 14.0, CFG)
    assert r["regime"] == "NORMAL"


def test_regime_missing_data_is_cautious():
    r = guards.regime(None, None, CFG)
    assert r["regime"] == "CAUTIOUS"


def test_size_position_respects_20pct_cap():
    # huge ATR → risk-based qty tiny; small ATR → capped by 20% of portfolio
    qty = guards.size_position(cash=100000, price=1000, atr=1.0,
                               portfolio_value=100000, cfg=CFG)
    assert qty * 1000 <= 0.20 * 100000 + 1000  # within cap (+1 share tolerance)


def test_size_position_half_size():
    full = guards.size_position(100000, 1000, 5.0, 100000, CFG, half=False)
    half = guards.size_position(100000, 1000, 5.0, 100000, CFG, half=True)
    assert 0 < half <= full


def test_size_position_zero_on_bad_inputs():
    assert guards.size_position(0, 1000, 5.0, 100000, CFG) == 0
    assert guards.size_position(100000, 0, 5.0, 100000, CFG) == 0
    assert guards.size_position(100000, 1000, 0, 100000, CFG) == 0


def test_kill_switch():
    assert guards.kill_switch(-0.031, CFG) is True
    assert guards.kill_switch(-0.03, CFG) is True
    assert guards.kill_switch(-0.01, CFG) is False
    assert guards.kill_switch(0.05, CFG) is False
    assert guards.kill_switch(None, CFG) is False
