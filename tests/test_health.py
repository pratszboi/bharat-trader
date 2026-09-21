"""Tests for the HealthTracker."""
from src.data.health import HealthTracker


def test_record_and_summary():
    h = HealthTracker()
    h.record("yfinance", True, item="RELIANCE.NS")
    h.record("yfinance", False, item="DEAD.NS", reason="no price data")
    h.record("news", True)
    s = h.summary()
    assert s["yfinance"]["ok"] == 1
    assert s["yfinance"]["failed"] == 1
    assert any("DEAD.NS" in i for i in s["yfinance"]["items"])
    assert s["news"]["ok"] == 1
    assert s["telegram"]["ok"] == 0 and s["telegram"]["failed"] == 0


def test_items_capped_at_20():
    h = HealthTracker()
    for i in range(30):
        h.record("news", False, item=f"T{i}.NS", reason="x")
    assert len(h.summary()["news"]["items"]) == 20
    assert h.summary()["news"]["failed"] == 30


def test_unknown_source_accepted():
    h = HealthTracker()
    h.record("custom_src", True)
    assert h.summary()["custom_src"]["ok"] == 1


def test_from_dict_roundtrip():
    h = HealthTracker()
    h.record("llm_groq", False, item="advisory", reason="RateLimit")
    h2 = HealthTracker.from_dict(h.to_dict())
    assert h2.summary()["llm_groq"]["failed"] == 1
    assert h2.summary()["llm_groq"]["items"] == ["advisory (RateLimit)"]


def test_never_raises():
    h = HealthTracker()
    h.record(None, True)  # type: ignore
    h.record("yfinance", "yes")  # type: ignore
    s = h.summary()
    assert isinstance(s, dict)
    assert HealthTracker.from_dict(None).summary()["yfinance"]["ok"] == 0
