"""Event-study module: link news events to subsequent price moves.

For every material headline we store an event {date, ticker, category}.
Once enough trading days have passed, we compute the abnormal return
(stock return minus NIFTY return) over 1/5/20-day windows and store it.
category_stats() then answers "last time <category> news hit <ticker>,
what happened on average?" — fed back into the scorer as the event bias.

All functions are pure/deterministic; persistence lives in state.json.
"""
from __future__ import annotations

import pandas as pd

CATEGORY_KEYWORDS = {
    "earnings": ["results", "quarter", "q1", "q2", "q3", "q4", "net profit",
                 "earnings", "guidance"],
    "corporate_action": ["merger", "acquisition", "buyback", "dividend",
                         "split", "bonus", "delisting"],
    "regulatory": ["sebi", "rbi", "fine", "penalty", "probe", "ban",
                   "approval", "notice", "investigation"],
    "management": ["ceo", "cfo", "resign", "appoint", "chairman", "board"],
    "macro": ["budget", "rate cut", "rate hike", "inflation", "gdp",
              "monsoon", "rbi policy"],
}
WINDOWS = (1, 5, 20)


def categorize(title: str) -> str:
    t = (title or "").lower()
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(k in t for k in kws):
            return cat
    return "general"


def record_event(events: list[dict], ticker: str, date: str,
                 headline: dict) -> bool:
    """Append a new event unless the same ticker+headline was already logged.
    Returns True if added."""
    title = str(headline.get("title", ""))[:220]
    if not title:
        return False
    for e in events:
        if e.get("ticker") == ticker and e.get("title") == title:
            return False
    events.append({
        "date": date, "ticker": ticker, "title": title,
        "category": categorize(title),
        "source": str(headline.get("source", ""))[:60],
        "done": False, "car_1d": None, "car_5d": None, "car_20d": None,
    })
    return True


def _abnormal(price: pd.Series, bench: pd.Series, start: pd.Timestamp,
             days: int) -> float | None:
    try:
        idx = price.index[price.index >= start]
        bidx = bench.index[bench.index >= start]
        if len(idx) < days + 1 or len(bidx) < days + 1:
            return None
        p0, p1 = float(price.loc[idx[0]]), float(price.loc[idx[days]])
        b0, b1 = float(bench.loc[bidx[0]]), float(bench.loc[bidx[days]])
        if p0 <= 0 or b0 <= 0:
            return None
        return (p1 / p0 - 1.0) - (b1 / b0 - 1.0)
    except Exception:
        return None


def update_completed(events: list[dict], prices: dict[str, pd.DataFrame],
                     bench: pd.DataFrame) -> int:
    """Fill CAR windows for events whose 20-day window has now elapsed.
    Returns number of events updated."""
    updated = 0
    try:
        bclose = bench["Close"] if bench is not None and not bench.empty else None
        if bclose is None:
            return 0
        for e in events:
            if e.get("done"):
                continue
            df = prices.get(e.get("ticker", ""))
            if df is None or df.empty:
                continue
            try:
                start = pd.to_datetime(e["date"])
            except Exception:
                e["done"] = True
                continue
            cars = {}
            ok = True
            for w in WINDOWS:
                car = _abnormal(df["Close"], bclose, start, w)
                cars[w] = car
                if car is None:
                    ok = False
            if ok:
                e["car_1d"], e["car_5d"], e["car_20d"] = (
                    round(cars[1] * 100, 2), round(cars[5] * 100, 2),
                    round(cars[20] * 100, 2))
                e["done"] = True
                updated += 1
            elif (pd.Timestamp.today().normalize() - start).days > 60:
                e["done"] = True  # stale (e.g. ticker delisted) — stop retrying
    except Exception:
        pass
    return updated


def category_stats(events: list[dict], ticker: str,
                   category: str) -> dict:
    """Historical abnormal-return stats for ticker+category. {} if no data."""
    try:
        cars = [e["car_5d"] for e in events
                if e.get("ticker") == ticker and e.get("category") == category
                and e.get("done") and e.get("car_5d") is not None]
        if not cars:
            return {}
        s = pd.Series(cars)
        return {"n": len(cars),
                "mean_car_5d": round(float(s.mean()), 2),
                "median_car_5d": round(float(s.median()), 2)}
    except Exception:
        return {}


def bias_for(ticker: str, material: list[dict], events: list[dict]) -> dict:
    """Aggregate event bias for scoring: average of per-category mean CARs,
    scaled to [-100, +100] (1% CAR ≈ 20 points)."""
    try:
        cats = {categorize(str(h.get("title", ""))) for h in material}
        parts, notes = [], []
        for cat in cats:
            st = category_stats(events, ticker, cat)
            if st and st["n"] >= 1:
                parts.append(st["mean_car_5d"])
                notes.append(
                    f"past '{cat}' news: avg {st['mean_car_5d']:+.1f}% vs NIFTY "
                    f"over 5d (n={st['n']})")
        if not parts:
            return {"bias": 0.0, "note": "no event history yet"}
        avg = sum(parts) / len(parts)
        bias = max(-100.0, min(100.0, avg * 20.0))
        return {"bias": round(bias, 1),
                "note": "; ".join(notes) or "no event history yet"}
    except Exception:
        return {"bias": 0.0, "note": "event study failed"}
