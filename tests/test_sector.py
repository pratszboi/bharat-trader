"""Tests for the sector-aware agent (synthetic data)."""
import numpy as np
import pandas as pd

from src.agents import sector


def _df(end, start=100.0, n=200, seed=1):
    rng = np.random.default_rng(seed)
    # geometric path from start to end
    drift = (np.log(end / start)) / n
    rets = drift + rng.normal(0, 0.005, n)
    p = start * np.exp(np.cumsum(rets))
    # force the exact endpoint for deterministic assertions
    p = p * (end / p[-1])
    idx = pd.bdate_range("2025-01-01", periods=n)
    s = pd.Series(p, index=idx)
    return pd.DataFrame({"Open": s, "High": s * 1.01, "Low": s * 0.99,
                         "Close": s, "Volume": 1000})


def test_outperformer_beats_peers():
    prices = {
        "AAA.NS": _df(200.0),          # +100% over ~9.5 months
        "BBB.NS": _df(105.0, seed=2),  # +5%
        "CCC.NS": _df(95.0, seed=3),   # -5%
    }
    sectors = {t: "IT" for t in prices}
    r = sector.analyze("AAA.NS", "IT", prices, sectors)
    assert r["ok"] is True
    assert r["facts"]["n_peers"] == 2
    assert r["facts"]["relative_strength_6m_pct"] > 30
    assert r["score"] > 50
    assert any("outperforming" in x for x in r["reasons"])


def test_laggard_scores_below_neutral():
    prices = {
        "AAA.NS": _df(160.0),
        "BBB.NS": _df(105.0, seed=2),
        "CCC.NS": _df(60.0, seed=3),   # -40%
    }
    sectors = {t: "IT" for t in prices}
    r = sector.analyze("CCC.NS", "IT", prices, sectors)
    assert r["score"] < 50
    assert any("lagging" in x for x in r["reasons"])


def test_sector_momentum_tailwind():
    prices = {f"S{i}.NS": _df(130.0, seed=10 + i) for i in range(4)}
    prices["ME.NS"] = _df(100.0, seed=99)  # flat while sector rips
    sectors = {t: "Metals" for t in prices}
    r = sector.analyze("ME.NS", "Metals", prices, sectors)
    assert r["facts"]["sector_momentum"] == "tailwind"
    assert r["facts"]["sector_3m_median_pct"] > 5


def test_sector_momentum_headwind():
    prices = {f"S{i}.NS": _df(70.0, seed=10 + i) for i in range(4)}
    prices["ME.NS"] = _df(100.0, seed=99)
    sectors = {t: "Metals" for t in prices}
    r = sector.analyze("ME.NS", "Metals", prices, sectors)
    assert r["facts"]["sector_momentum"] == "headwind"


def test_no_peers_is_neutral():
    prices = {"LONE.NS": _df(120.0)}
    r = sector.analyze("LONE.NS", "Realty", prices, {"LONE.NS": "Realty"})
    assert r["ok"] is True
    assert r["score"] == 50.0
    assert r["facts"]["n_peers"] == 0


def test_lens_lookup():
    lens = sector.lens_for("Banking")
    assert "returnOnEquity" in lens["metrics"]
    assert sector.lens_for("NoSuchSector") == {}
    assert "RBI" in sector.sector_news_terms("Banking")
    assert sector.sector_news_terms("NoSuchSector") == []


def test_never_raises_on_garbage():
    r = sector.analyze("X.NS", None, {}, {})
    assert r["score"] == 50.0
    r = sector.analyze("X.NS", "IT", {"X.NS": pd.DataFrame()}, {"X.NS": "IT"})
    assert 0.0 <= r["score"] <= 100.0
