"""Tests for the paper broker + Indian cost model."""
from src.broker.paper import PaperBroker, estimate_costs


def test_costs_buy_side():
    c = estimate_costs(100000, "buy")
    assert c["stamp"] > 0 and c["stt"] == 0
    assert c["brokerage"] == 20.0  # capped: 0.1% of 100k = 100 → capped 20
    assert c["total"] > 0


def test_costs_sell_side():
    c = estimate_costs(100000, "sell")
    assert c["stt"] == 100.0  # 0.1% of 100k
    assert c["stamp"] == 0
    assert c["total"] > 0


def test_costs_small_order_no_cap():
    c = estimate_costs(10000, "buy")
    assert c["brokerage"] == 10.0  # 0.1% of 10k, under cap


def test_gst_is_18pct_of_brokerage_plus_txn():
    c = estimate_costs(50000, "buy")
    assert abs(c["gst"] - 0.18 * (c["brokerage"] + c["txn"])) < 0.01


def test_buy_reduces_cash_by_value_plus_costs():
    b = PaperBroker(100000.0)
    tr = b.buy("RELIANCE.NS", 10, 1000.0, "2026-09-21")
    assert tr is not None
    assert b.cash < 100000.0 - 10000.0  # value + costs deducted
    assert b.positions["RELIANCE.NS"]["qty"] == 10
    assert b.positions["RELIANCE.NS"]["avg_price"] == 1000.0


def test_buy_insufficient_cash_rejected():
    b = PaperBroker(100.0)
    assert b.buy("RELIANCE.NS", 10, 1000.0, "2026-09-21") is None
    assert b.cash == 100.0


def test_sell_adds_cash_and_reports_pnl():
    b = PaperBroker(100000.0)
    b.buy("INFY.NS", 10, 1000.0, "2026-09-21")
    cash_after_buy = b.cash
    tr = b.sell("INFY.NS", 10, 1100.0, "2026-09-22")
    assert tr is not None
    assert b.cash > cash_after_buy
    assert "INFY.NS" not in b.positions
    assert tr["pnl"] > 0  # 10% gain beats costs


def test_sell_unheld_rejected():
    b = PaperBroker(100000.0)
    assert b.sell("INFY.NS", 5, 1000.0, "2026-09-21") is None


def test_portfolio_value():
    b = PaperBroker(50000.0)
    b.buy("TCS.NS", 10, 1000.0, "2026-09-21")
    v = b.value({"TCS.NS": 1100.0})
    assert v > 50000.0  # 10% unrealized gain minus costs
    assert v < 50000.0 + 1000.0 + 1  # can't exceed gain + rounding
