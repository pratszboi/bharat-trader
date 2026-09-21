"""Paper broker with an Indian delivery-trade cost model.

Costs per order (Zerodha-style, delivery):
  brokerage  = min(₹20, 0.1% of value)
  STT        = 0.1% on SELL only
  stamp duty = 0.015% on BUY only
  exchange txn charges = 0.00345%
  SEBI charges = ₹10 per crore (value * 10 / 1e7)
  GST = 18% on (brokerage + txn charges)

Trades execute at the latest daily close. Delivery-only (no leverage).
"""
from __future__ import annotations


def estimate_costs(value: float, side: str) -> dict:
    """Return cost breakdown for one order. Never raises."""
    try:
        v = max(0.0, float(value))
    except Exception:
        v = 0.0
    brokerage = min(20.0, 0.001 * v)
    txn = 0.0000345 * v
    sebi = v * 10.0 / 1e7
    gst = 0.18 * (brokerage + txn)
    stt = 0.001 * v if side == "sell" else 0.0
    stamp = 0.00015 * v if side == "buy" else 0.0
    total = brokerage + txn + sebi + gst + stt + stamp
    return {"brokerage": round(brokerage, 2), "stt": round(stt, 2),
            "stamp": round(stamp, 2), "txn": round(txn, 2),
            "sebi": round(sebi, 2), "gst": round(gst, 2),
            "total": round(total, 2)}


class PaperBroker:
    def __init__(self, cash: float, positions: dict | None = None):
        self.cash = float(cash)
        # positions: ticker -> {"qty": int, "avg_price": float, "buy_date": str}
        self.positions: dict = {k: dict(v) for k, v in (positions or {}).items()}

    def buy(self, ticker: str, qty: int, price: float,
            date: str) -> dict | None:
        """Market buy at `price`. Returns trade dict or None if unaffordable."""
        try:
            qty, price = int(qty), float(price)
            if qty <= 0 or price <= 0:
                return None
            value = qty * price
            costs = estimate_costs(value, "buy")
            total = value + costs["total"]
            if total > self.cash + 1e-9:
                return None
            self.cash -= total
            pos = self.positions.get(ticker)
            if pos:
                new_qty = pos["qty"] + qty
                pos["avg_price"] = (pos["avg_price"] * pos["qty"] +
                                    value) / new_qty
                pos["qty"] = new_qty
            else:
                self.positions[ticker] = {"qty": qty, "avg_price": price,
                                          "buy_date": date}
            return {"date": date, "ticker": ticker, "side": "BUY", "qty": qty,
                    "price": round(price, 2), "value": round(value, 2),
                    "costs": costs["total"]}
        except Exception:
            return None

    def sell(self, ticker: str, qty: int, price: float,
             date: str) -> dict | None:
        """Market sell at `price`. Returns trade dict or None if not held."""
        try:
            qty, price = int(qty), float(price)
            pos = self.positions.get(ticker)
            if not pos or qty <= 0 or price <= 0 or pos["qty"] < qty:
                return None
            value = qty * price
            costs = estimate_costs(value, "sell")
            self.cash += value - costs["total"]
            pnl = (price - pos["avg_price"]) * qty - costs["total"]
            pos["qty"] -= qty
            if pos["qty"] <= 0:
                del self.positions[ticker]
            return {"date": date, "ticker": ticker, "side": "SELL", "qty": qty,
                    "price": round(price, 2), "value": round(value, 2),
                    "costs": costs["total"], "pnl": round(pnl, 2)}
        except Exception:
            return None

    def value(self, prices: dict[str, float]) -> float:
        """Total portfolio value = cash + Σ qty × latest price."""
        total = self.cash
        try:
            for t, pos in self.positions.items():
                p = prices.get(t)
                if p:
                    total += pos["qty"] * float(p)
        except Exception:
            pass
        return round(total, 2)

    def to_dict(self) -> dict:
        return {"cash": round(self.cash, 2), "positions": self.positions}
