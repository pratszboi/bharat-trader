"""Tests for the research/audit file writer (tmp dirs, synthetic ctx)."""
import json
from pathlib import Path

from src.notify import research as R


def _ctx(**kw):
    base = {
        "date": "2026-09-21",
        "regime": {"regime": "NORMAL", "reason": "test"},
        "ranked": [
            {"ticker": "INFY.NS", "sector": "IT", "score": 42.5,
             "label": "BUY",
             "parts": {"technical": 40, "longterm": 20, "fundamental": 30,
                       "news": 60, "event": 0}},
            {"ticker": "TCS.NS", "sector": "IT", "score": -30.0,
             "label": "SELL",
             "parts": {"technical": -40, "longterm": -10, "fundamental": 0,
                       "news": 0, "event": 0}},
        ],
        "trades": [{"date": "2026-09-21", "side": "BUY", "qty": 5,
                    "ticker": "INFY.NS", "price": 1500.0,
                    "reason": "score +42"}],
        "positions": [{"ticker": "INFY.NS", "qty": 5, "avg_price": 1500.0,
                       "mkt_price": 1520.0, "unreal_pct": 1.33}],
        "portfolio_value": 100500.0,
        "day_pnl_pct": 0.5,
        "cash": 93000.0,
        "health": {"yfinance": {"ok": 100, "failed": 1,
                                "items": ["DEAD.NS (no price data)"]},
                   "news": {"ok": 15, "failed": 0, "items": []},
                   "telegram": {"ok": 1, "failed": 0, "items": []}},
        "llm": {"calls": 2, "max_calls": 15, "total_tokens": 800,
                "provider": "groq", "fallbacks": []},
        "notes": ["note one"],
        "errors": [],
        "jsonl": {"date": "2026-09-21", "regime": "NORMAL"},
    }
    base.update(kw)
    return base


def _state():
    return {
        "cash": 93000.0,
        "positions": {"INFY.NS": {"qty": 5, "avg_price": 1500.0,
                                 "buy_date": "2026-09-21"}},
        "trades": [
            {"date": "2026-09-18", "ticker": "TCS.NS", "side": "BUY",
             "qty": 3, "price": 3000.0},
            {"date": "2026-09-21", "ticker": "TCS.NS", "side": "SELL",
             "qty": 3, "price": 3100.0, "pnl": 285.0},
        ],
        "llm_usage": {"calls": 5, "prompt_tokens": 1000,
                      "completion_tokens": 500, "runs": 2},
        "run_history": [
            {"date": "2026-09-18", "portfolio_value": 100000.0,
             "day_pnl_pct": 0.0, "regime": "NORMAL", "trades": 1,
             "nifty": 25000.0},
            {"date": "2026-09-21", "portfolio_value": 100500.0,
             "day_pnl_pct": 0.5, "regime": "NORMAL", "trades": 1,
             "nifty": 25100.0},
        ],
        "inception_nifty": 25000.0,
    }


def test_append_daily_log(tmp_path):
    ctx = _ctx()
    assert R.append_daily_log(tmp_path, ctx) is True
    text = (tmp_path / "research" / "daily-log.md").read_text()
    assert "## 2026-09-21" in text
    assert "INFY.NS" in text and "BUY" in text
    assert "Data & API health" in text
    assert "DEAD.NS" in text
    # append again → two entries
    assert R.append_daily_log(tmp_path, ctx) is True
    text2 = (tmp_path / "research" / "daily-log.md").read_text()
    assert text2.count("## 2026-09-21") == 2


def test_daily_log_never_raises(tmp_path):
    assert R.append_daily_log(tmp_path, {}) is True
    # a path whose parent is a regular file cannot be created → returns False
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    assert R.append_daily_log(blocker / "sub", _ctx()) is False


def test_rewrite_performance(tmp_path):
    assert R.rewrite_performance(tmp_path, _state(), 25200.0) is True
    text = (tmp_path / "research" / "performance.md").read_text()
    assert "Equity curve" in text
    assert "100500" in text.replace(",", "") or "₹100,500" in text
    assert "Win rate: 100.0%" in text
    assert "NIFTY" in text
    # benchmark math: nifty 25000 → 25200 = +0.80%; ours +0.50%
    assert "+0.80%" in text


def test_rewrite_performance_no_benchmark(tmp_path):
    st = _state()
    st.pop("inception_nifty")
    for h in st["run_history"]:
        h.pop("nifty", None)
    assert R.rewrite_performance(tmp_path, st, None) is True
    text = (tmp_path / "research" / "performance.md").read_text()
    assert "not yet available" in text


def test_append_run_jsonl(tmp_path):
    rec = {"date": "2026-09-21", "scores": {"INFY.NS": 42.5}}
    assert R.append_run_jsonl(tmp_path, rec) is True
    lines = (tmp_path / "research" / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["scores"]["INFY.NS"] == 42.5


def test_write_all(tmp_path):
    out = R.write_all(tmp_path, _ctx(), _state(), 25200.0)
    assert out == {"daily-log.md": True, "performance.md": True,
                   "runs.jsonl": True}
    assert (tmp_path / "research" / "daily-log.md").exists()
