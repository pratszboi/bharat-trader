"""Tests for the deterministic scorer (v2 weights)."""
from src.agents import scorer


def _agent(s, reasons=None):
    return {"score": s, "reasons": reasons or ["x"]}


def _lt(s):
    return {"score": s, "reasons": ["lt"]}  # 0-100 scale


def test_weights_sum_to_one():
    assert abs(sum(scorer.WEIGHTS.values()) - 1.0) < 1e-9


def test_all_max_gives_100():
    r = scorer.combine(_agent(100), _lt(100), _agent(100), _agent(100),
                       {"bias": 100})
    assert r["score"] == 100.0


def test_all_min_gives_minus_100():
    r = scorer.combine(_agent(-100), _lt(0), _agent(-100), _agent(-100),
                       {"bias": -100})
    assert r["score"] == -100.0


def test_weighted_math():
    # only technical fires: 100 * 0.30 = 30
    r = scorer.combine(_agent(100), _lt(50), _agent(0), _agent(0),
                       {"bias": 0})
    assert r["score"] == 30.0


def test_longterm_scale_conversion():
    # longterm 100 (0-100) → +100 signed → 100 * 0.15 = 15
    r = scorer.combine(_agent(0), _lt(100), _agent(0), _agent(0),
                       {"bias": 0})
    assert r["score"] == 15.0
    # longterm 0 → -100 signed → -15
    r = scorer.combine(_agent(0), _lt(0), _agent(0), _agent(0),
                       {"bias": 0})
    assert r["score"] == -15.0
    # longterm 50 → neutral → 0
    r = scorer.combine(_agent(0), _lt(50), _agent(0), _agent(0),
                       {"bias": 0})
    assert r["score"] == 0.0


def test_sector_tilts_fundamental():
    base = scorer.combine(_agent(0), _lt(50), _agent(0), _agent(0),
                          {"bias": 0})
    assert base["score"] == 0.0
    up = scorer.combine(_agent(0), _lt(50), _agent(0), _agent(0),
                        {"bias": 0},
                        {"score": 100,
                         "facts": {"relative_strength_6m_pct": 5.0,
                                   "sector_momentum": "tailwind"}})
    # tilt = +20 on fundamental part; 20 * 0.20 weight = +4
    assert up["score"] == 4.0
    assert any("sector" in x for x in up["reasons"])
    down = scorer.combine(_agent(0), _lt(50), _agent(0), _agent(0),
                          {"bias": 0}, {"score": 0, "facts": {}})
    assert down["score"] == -4.0


def test_clamps_out_of_range_inputs():
    r = scorer.combine(_agent(999), _lt(50), _agent(-999), _agent(0),
                       {"bias": 0})
    assert -100.0 <= r["score"] <= 100.0
    assert r["score"] == 10.0  # 100*.30 + -100*.20 = 30 - 20


def test_missing_inputs_default_zero():
    r = scorer.combine({}, {}, {}, {}, {})
    assert r["score"] == 0.0
    assert r["reasons"]


def test_reasons_mention_each_agent():
    r = scorer.combine(_agent(10, ["t"]), _lt(60), _agent(20, ["f"]),
                       _agent(30, ["n"]), {"bias": 40, "note": "ev"})
    joined = " ".join(r["reasons"])
    for k in ("technical", "longterm", "fundamental", "news", "event"):
        assert k in joined


def test_label_thresholds():
    assert scorer.label(30.0) == "BUY"
    assert scorer.label(29.9) == "HOLD"
    assert scorer.label(-25.0) == "SELL"
    assert scorer.label(-24.9) == "HOLD"
    assert scorer.label(0.0) == "HOLD"
