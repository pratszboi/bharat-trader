"""Tests for the intraday guardian and the liquidity filter."""
import numpy as np
import pandas as pd
from unittest.mock import patch

from src.engine import guardian
from src.risk import guards


def _df(close, vol=1_000_000.0, seed=7):
    rng = np.random.default_rng(seed)
    c = np.asarray(close, dtype=float)
    n = len(c)
    noise = rng.normal(0, 0.002, n)
    h = c * (1.006 + np.abs(noise))
    l = c * (0.994 - np.abs(noise))
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"Open": c, "High": h, "Low": l, "Close": c,
                         "Volume": float(vol)}, index=idx)


# ── liquidity filter ───────────────────────────────────────────────
def test_avg_turnover_known_values():
    df = _df(np.full(30, 100.0), vol=200_000.0)
    assert guards.avg_turnover(df) == 100.0 * 200_000.0


def test_avg_turnover_fails_closed():
    assert guards.avg_turnover(pd.DataFrame()) == 0.0
    assert guards.avg_turnover(pd.DataFrame({"Close": [1.0]})) == 0.0


# ── guardian signals ───────────────────────────────────────────────
def _crash_df():
    c = np.linspace(100, 150, 120)
    c[-5:] = np.linspace(c[-6], c[-6] * 0.80, 5)
    return _df(c)


def test_guardian_flags_chandelier_break():
    with patch.object(guardian.market, "fetch_daily",
                      return_value=_crash_df()):
        sig = guardian._check_position("CRASH.NS", {"qty": 10}, -25.0)
    assert sig is not None and "error" not in sig
    assert any("Chandelier" in r for r in sig["reasons"])


def test_guardian_flags_score_collapse():
    df = _df(np.linspace(150, 100, 120))  # steady bleed → negative score
    with patch.object(guardian.market, "fetch_daily", return_value=df):
        sig = guardian._check_position("BLEED.NS", {"qty": 10}, 1000.0)
    assert sig is not None and "error" not in sig
    assert any("score" in r for r in sig["reasons"])


def test_guardian_quiet_on_healthy_position():
    df = _df(np.linspace(100, 150, 120))
    with patch.object(guardian.market, "fetch_daily", return_value=df):
        sig = guardian._check_position("GOOD.NS", {"qty": 10}, -25.0)
    assert sig is None


def test_guardian_handles_fetch_failure():
    with patch.object(guardian.market, "fetch_daily",
                      side_effect=RuntimeError("no network")):
        sig = guardian._check_position("DEAD.NS", {"qty": 10}, -25.0)
    assert sig is not None and "error" in sig


def test_guardian_main_dry_run_no_positions(capsys):
    # real state.json currently holds no positions → quiet no-op
    rc = guardian.main(["--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "nothing held" in out
