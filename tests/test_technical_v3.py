"""Tests for technical v3 indicators: ADX/DMI, Supertrend, CMF, Bollinger,
Stochastic, rVol, Chandelier, and the extended score model."""
import numpy as np
import pandas as pd

from src.agents import technical


def _df(close, vol=None, seed=7):
    rng = np.random.default_rng(seed)
    c = np.asarray(close, dtype=float)
    n = len(c)
    noise = rng.normal(0, 0.002, n)
    h = c * (1.006 + np.abs(noise))
    l = c * (0.994 - np.abs(noise))
    v = np.full(n, 1_000_000.0) if vol is None else np.asarray(vol,
                                                              dtype=float)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"Open": c, "High": h, "Low": l, "Close": c,
                         "Volume": v}, index=idx)


def _uptrend(n=120):
    return _df(np.linspace(100, 150, n))


def _downtrend(n=120):
    return _df(np.linspace(150, 100, n))


def _chop(n=120):
    rng = np.random.default_rng(3)
    c = 100 + np.cumsum(rng.normal(0, 0.4, n))
    return _df(c, seed=11)


# ── ADX / DMI ──────────────────────────────────────────────────────────
def test_adx_strong_uptrend():
    adx, pdi, mdi = technical.adx_dmi(_uptrend())
    assert float(adx.iloc[-1]) > 25.0
    assert float(pdi.iloc[-1]) > float(mdi.iloc[-1])


def test_adx_strong_downtrend():
    adx, pdi, mdi = technical.adx_dmi(_downtrend())
    assert float(adx.iloc[-1]) > 25.0
    assert float(mdi.iloc[-1]) > float(pdi.iloc[-1])


def test_adx_weak_in_chop():
    adx, _, _ = technical.adx_dmi(_chop())
    assert float(adx.iloc[-1]) < 30.0


# ── Supertrend ─────────────────────────────────────────────────────────
def test_supertrend_bullish_in_rally():
    direction, line = technical.supertrend(_uptrend())
    assert int(direction.iloc[-1]) == 1
    assert float(line.iloc[-1]) < float(_uptrend()["Close"].iloc[-1])


def test_supertrend_flips_bearish_on_crash():
    df = _uptrend()
    c = df["Close"].to_numpy().copy()
    c[-5:] = np.linspace(c[-6], c[-6] * 0.80, 5)  # sharp drop
    df = _df(c, seed=7)
    direction, _ = technical.supertrend(df)
    assert int(direction.iloc[-1]) == -1


# ── CMF ────────────────────────────────────────────────────────────────
def test_cmf_positive_on_accumulation():
    n = 60
    c = np.linspace(100, 120, n)
    # closes pinned near the highs, volume rising
    df = pd.DataFrame({
        "High": c * 1.001, "Low": c * 0.99, "Close": c * 1.0005,
        "Volume": np.linspace(1e6, 3e6, n)})
    assert float(technical.cmf(df).iloc[-1]) > 0.05


def test_cmf_negative_on_distribution():
    n = 60
    c = np.linspace(120, 100, n)
    df = pd.DataFrame({
        "High": c * 1.01, "Low": c * 0.999, "Close": c * 0.9995,
        "Volume": np.linspace(1e6, 3e6, n)})
    assert float(technical.cmf(df).iloc[-1]) < -0.05


# ── Bollinger / Stochastic / rVol / Chandelier ─────────────────────────
def test_bollinger_pctb_sane():
    pctb, bw = technical.bollinger(_uptrend()["Close"])
    assert 0.0 <= float(pctb.iloc[-1]) <= 1.2
    assert float(bw.iloc[-1]) > 0


def test_stochastic_bounds():
    k, d = technical.stochastic(_uptrend())
    assert 0.0 <= float(k.iloc[-1]) <= 100.0
    assert 0.0 <= float(d.iloc[-1]) <= 100.0


def test_rvol_flat_volume_is_one():
    assert abs(float(technical.rvol(_uptrend()).iloc[-1]) - 1.0) < 0.05


def test_chandelier_below_price_and_ratchets():
    df = _uptrend()
    stop = technical.chandelier(df)
    assert float(stop.iloc[-1]) < float(df["Close"].iloc[-1])
    # ratchet: never decreases
    assert bool((stop.diff().dropna() >= -1e-9).all())


# ── analyze() score model ──────────────────────────────────────────────
def test_analyze_uptrend_scores_positive():
    res = technical.analyze(_uptrend())
    assert res["ok"] is True
    assert res["score"] > 0
    for key in ("adx", "supertrend_dir", "cmf", "bollinger_pctb",
                "bandwidth_pctile", "stoch_k", "rvol",
                "dist_52wh_pct", "chandelier_stop"):
        assert key in res, f"missing {key}"
    assert res["supertrend_dir"] == 1
    assert -100.0 <= res["score"] <= 100.0


def test_analyze_downtrend_scores_negative():
    res = technical.analyze(_downtrend())
    assert res["ok"] is True
    assert res["score"] < 0
    assert res["supertrend_dir"] == -1


def test_analyze_insufficient_history():
    res = technical.analyze(_uptrend(n=30))
    assert res["ok"] is False
    assert res["score"] == 0.0


def test_analyze_never_raises_on_gappy_data():
    df = _uptrend()
    df.loc[df.index[10:20], "Volume"] = np.nan
    df.loc[df.index[40], "High"] = df.loc[df.index[40], "Low"]  # zero range
    res = technical.analyze(df)
    assert -100.0 <= res["score"] <= 100.0
