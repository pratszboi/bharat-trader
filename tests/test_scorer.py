"""Tests for the deterministic scorer."""
from src.agents import scorer


def _agent(s, reasons=None):
    return {"score": s, "reasons": reasons or ["x"]}


def test_weights_sum_to_one():
    assert abs(sum(scorer.WEIGHTS.values()) - 1.0) < 1e-9


def test_all_max_gives_100():
    r = scorer.combine(_agent(100), _agent(100), _agent(100),
                       {"bias": 100})
    assert r["score"] == 100.0


def test_all_min_gives_minus_100():
    r = scorer.combine(_agent(-100), _agent(-100), _agent(-100),
                       {"bias": -100})
    assert r["score"] == -100.0


def test_weighted_math():
    # only technical fires: 100 * 0.35 = 35
    r = scorer.combine(_agent(100), _agent(0), _agent(0), {"bias": 0})
    assert r["score"] == 35.0


def test_clamps_out_of_range_inputs():
    r = scorer.combine(_agent(999), _agent(-999), _agent(0), {"bias": 0})
    assert -100.0 <= r["score"] <= 100.0
    assert r["score"] == 5.0  # 100*.35 + -100*.30


def test_missing_inputs_default_zero():
    r = scorer.combine({}, {}, {}, {})
    assert r["score"] == 0.0
    assert r["reasons"]


def test_reasons_mention_each_agent():
    r = scorer.combine(_agent(10, ["t"]), _agent(20, ["f"]),
                       _agent(30, ["n"]), {"bias": 40, "note": "ev"})
    joined = " ".join(r["reasons"])
    assert "technical" in joined and "fundamental" in joined
    assert "news" in joined and "event" in joined


def test_label_thresholds():
    assert scorer.label(30.0) == "BUY"
    assert scorer.label(29.9) == "HOLD"
    assert scorer.label(-25.0) == "SELL"
    assert scorer.label(-24.9) == "HOLD"
    assert scorer.label(0.0) == "HOLD"
