"""Tests for the 10-year statistical memory agent (synthetic data)."""
import numpy as np
import pandas as pd

from src.agents import longterm


def _df(prices, start="2016-01-04"):
    idx = pd.bdate_range(start, periods=len(prices))
    p = pd.Series(prices, index=idx, dtype=float)
    return pd.DataFrame({"Open": p, "High": p * 1.01, "Low": p * 0.99,
                         "Close": p, "Volume": 1000})


def _steady_compounder(n=2600, start=100.0, drift=0.0006, seed=7):
    rng = np.random.default_rng(seed)
    rets = drift + rng.normal(0, 0.012, n)
    return start * np.exp(np.cumsum(rets))


def test_strong_compounder_scores_high():
    df = _df(_steady_compounder(drift=0.0012))
    r = longterm.analyze(df)
    assert r["ok"] is True
    assert r["score"] >= 70
    assert r["facts"]["cagr_pct"] is not None
    assert r["facts"]["cagr_pct"] > 10
    assert r["facts"]["trend_slope_up"] is True
    assert r["facts"]["pos_year_frac"] >= 0.6


def test_wealth_destroyer_scores_low():
    prices = _steady_compounder()
    # reverse the drift: long decline
    declining = prices[0] * np.exp(np.cumsum(
        -0.0009 + np.random.default_rng(3).normal(0, 0.012, len(prices))))
    df = _df(declining)
    r = longterm.analyze(df)
    assert r["ok"] is True
    assert r["score"] <= 40
    assert r["facts"]["cagr_pct"] < 0


def test_facts_have_expected_keys():
    df = _df(_steady_compounder())
    r = longterm.analyze(df)
    for k in ("years", "cagr_pct", "ann_vol_pct", "max_drawdown_pct",
              "dist_ath_pct", "vs_200dma_pct", "pos_year_frac",
              "trend_slope_up"):
        assert k in r["facts"], k


def test_short_history_is_neutral():
    df = _df([100.0] * 100)
    r = longterm.analyze(df)
    assert r["ok"] is False
    assert r["score"] == 50.0  # neutral default


def test_empty_and_none_safe():
    assert longterm.analyze(pd.DataFrame())["score"] == 50.0
    assert longterm.analyze(None)["score"] == 50.0


def test_max_drawdown_math():
    # 100 → 200 → 100: 50% drawdown
    p = [100.0] * 1300 + [200.0] * 650 + [100.0] * 650
    df = _df(p)
    r = longterm.analyze(df)
    assert r["ok"] is True
    assert abs(r["facts"]["max_drawdown_pct"] - 50.0) < 1.0


def test_score_bounded():
    df = _df(_steady_compounder(seed=99, drift=0.002))
    r = longterm.analyze(df)
    assert 0.0 <= r["score"] <= 100.0
