"""Intraday guardian — lightweight position watchdog for market hours.

Runs every ~30 min during NSE hours (see .github/workflows/guardian.yml).
For each held paper position it recomputes the technical score and the
Chandelier trailing stop on fresh daily bars and exits when:

  * latest price < Chandelier stop  → trend-break exit, or
  * technical score <= sell threshold → score-collapse exit.

Exit-only: it never opens positions (entries stay in the daily run, which
has the full scoring stack + news + LLM advisory). No LLM calls here, so
the Groq/Gemini budget is untouched.

On any exit it saves state.json and sends a Telegram alert. Quiet when
nothing happens — no spammy heartbeat messages.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from src.agents import technical
from src.broker.paper import PaperBroker
from src.data import market
from src.engine.run import load_config
from src.notify import telegram as tg
from src.store import state as store

IST = ZoneInfo("Asia/Kolkata")


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")


def _check_position(t: str, pos: dict, sell_th: float) -> dict | None:
    """Return an exit signal dict, or None if the position is healthy."""
    try:
        df = market.fetch_daily(t, period="1y")
    except Exception as e:
        return {"ticker": t, "error": f"data fetch failed: {e}"}
    if df is None or df.empty or len(df) < 60:
        return {"ticker": t, "error": "insufficient history"}
    try:
        res = technical.analyze(df)
    except Exception as e:
        return {"ticker": t, "error": f"technical.analyze failed: {e}"}
    if not res.get("ok"):
        return {"ticker": t, "error": "technical scoring not ok"}

    price = market.latest_close(df) or 0.0
    score = float(res.get("score", 0.0))
    stop = res.get("chandelier_stop")
    reasons = []
    if stop is not None and price > 0 and price < stop:
        reasons.append(f"Chandelier stop {stop:.0f} hit (px {price:.0f})")
    if score <= sell_th:
        reasons.append(f"score {score:+.0f} ≤ sell threshold {sell_th:+.0f}")
    if not reasons:
        return None
    return {"ticker": t, "price": price, "score": score,
            "reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="analyze only; do not save state, trade, or notify")
    args = ap.parse_args(argv)

    cfg = load_config()
    capital = float(cfg.get("capital", 100000.0))
    sell_th = float(cfg.get("scoring", {}).get("sell_threshold", -25.0))

    state = store.load(capital)
    broker = PaperBroker(state.get("cash", capital),
                         state.get("positions", {}))
    held = list(broker.positions)
    print(f"[guardian] {_now_ist()} dry_run={args.dry_run} "
          f"positions={len(held)}", flush=True)
    if not held:
        print("[guardian] nothing held — quiet exit", flush=True)
        return 0

    trades: list[dict] = []
    errors: list[str] = []
    today = datetime.now(IST).date().isoformat()
    for t in held:
        sig = _check_position(t, broker.positions[t], sell_th)
        if sig is None:
            continue
        if "error" in sig:
            errors.append(f"{t}: {sig['error']}")
            continue
        if args.dry_run:
            print(f"[guardian] DRY-RUN would sell {t}: "
                  f"{'; '.join(sig['reasons'])}", flush=True)
            continue
        tr = broker.sell(t, broker.positions[t]["qty"],
                         sig["price"], today)
        if tr:
            tr["reason"] = "guardian: " + "; ".join(sig["reasons"])
            trades.append(tr)
            print(f"[guardian] SOLD {t}: {tr['reason']}", flush=True)

    if errors:
        print(f"[guardian] {len(errors)} check errors: "
              f"{'; '.join(errors[:5])}", flush=True)

    if args.dry_run or not trades:
        if not trades:
            print("[guardian] all positions healthy — no alerts",
                  flush=True)
        return 0

    bd = {"cash": broker.cash, "positions": broker.positions}
    state.update({"cash": bd["cash"], "positions": bd["positions"]})
    state["trades"].extend(trades)
    state["run_history"].append({
        "date": today, "kind": "guardian", "time_ist": _now_ist(),
        "n_positions": len(bd["positions"]),
        "guardian_sells": len(trades),
    })
    if not store.save(state):
        print("[guardian] ERROR: state save failed", file=sys.stderr,
              flush=True)
        return 1

    lines = [f"🛡️ Guardian exit ({_now_ist()})"]
    for tr in trades:
        pnl = tr.get("pnl", 0) or 0
        lines.append(f"• SOLD {tr['ticker']} {tr['qty']} @ ₹{tr['price']:.0f} "
                     f"(P&L ₹{pnl:+.0f}) — {tr.get('reason', '')}")
    lines.append(f"Cash ₹{broker.cash:,.0f} · "
                 f"{len(bd['positions'])} positions held")
    tg.send("\n".join(lines))
    print(f"[guardian] done: {len(trades)} exits, alert sent", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
