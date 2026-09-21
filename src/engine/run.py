"""Bharat Trader — daily paper-trading engine.

Pipeline:
  load config + state → regime check → fetch market data → multi-agent
  fan-out (technical/fundamental/news) → event-study bias → deterministic
  weighted score → rank → LLM second opinion (advisory only, top-N) →
  risk gates → execute rebalances → event-study update → save state →
  build + send daily report.

The deterministic score is the ONLY thing the order path uses. The LLM
may add commentary; if it fails or no keys are set, everything still runs.

Usage:
  python -m src.engine.run            # full run (saves state, notifies)
  python -m src.engine.run --dry-run  # analysis only, no save/trade/notify
"""
from __future__ import annotations

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import yaml

from src.agents import advisor, event_study, fundamental, news_agent, scorer, technical
from src.broker.paper import PaperBroker
from src.data import market, news
from src.llm.client import LLMClient, LLMBudget
from src.notify import email as email_notify
from src.notify import report as report_mod
from src.notify import telegram as tg
from src.risk import guards
from src.store import state as store

IST = ZoneInfo("Asia/Kolkata")


def load_config() -> dict:
    try:
        with open(store.repo_root() / "config" / "settings.yaml",
                  encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _today() -> str:
    return datetime.now(IST).date().isoformat()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="analyze only; do not save state, trade, or notify")
    args = ap.parse_args(argv)

    cfg = load_config()
    capital = float(cfg.get("capital", 100000.0))
    universe = cfg.get("universe", []) or []
    scoring_cfg = cfg.get("scoring", {})
    weights = scoring_cfg.get("weights")
    buy_th = float(scoring_cfg.get("buy_threshold", 30.0))
    sell_th = float(scoring_cfg.get("sell_threshold", -25.0))
    outlets = cfg.get("outlets", {})
    primary, secondary = outlets.get("primary", []), outlets.get("secondary", [])

    today = _today()
    print(f"[run] date(IST)={today} dry_run={args.dry_run}", flush=True)

    state = store.load(capital)
    broker = PaperBroker(state.get("cash", capital),
                         state.get("positions", {}))

    # ── LLM (advisory only) ──────────────────────────────────────────
    llm_cfg = cfg.get("llm", {})
    budget = LLMBudget(llm_cfg.get("max_calls_per_run", 15))
    llm = LLMClient(budget,
                    groq_model=llm_cfg.get("groq_model",
                                           "llama-3.3-70b-versatile"),
                    gemini_model=llm_cfg.get("gemini_model",
                                             "gemini-2.5-flash-lite"),
                    temperature=float(llm_cfg.get("temperature", 0.0)))
    advise_n = int(llm_cfg.get("advise_top_n", 3))
    print(f"[run] LLM available={llm.available()} budget={budget.max_calls}",
          flush=True)

    # ── Regime ───────────────────────────────────────────────────────
    nifty = market.fetch_daily("^NSEI", period="6mo")
    vix_df = market.fetch_daily("^INDIAVIX", period="5d")
    vix = market.latest_close(vix_df)
    reg = guards.regime(nifty["Close"] if not nifty.empty else None,
                        vix, cfg)
    print(f"[run] regime={reg['regime']} ({reg['reason']})", flush=True)

    # ── Per-ticker pipeline ──────────────────────────────────────────
    results, prices, price_cache = [], {}, {}
    for ticker in universe:
        try:
            df = market.fetch_daily(ticker, period="1y")
            if df.empty or len(df) < 60:
                print(f"[skip] {ticker}: no usable price data", flush=True)
                continue
            price = market.latest_close(df)
            prices[ticker] = price
            price_cache[ticker] = df

            tech = technical.analyze(df)
            info = market.fetch_info(ticker)
            fund = fundamental.analyze(info)
            qname = (fund.get("name") or ticker.split(".")[0]).strip()
            heads = news.fetch_headlines(f"{qname} stock NSE",
                                         primary, secondary)
            nws = news_agent.analyze(heads)
            ev = event_study.bias_for(ticker, nws.get("material", []),
                                      state.get("events", []))
            score = scorer.combine(tech, fund, nws, ev, weights)
            results.append({"ticker": ticker, "price": price, "tech": tech,
                            "fund": fund, "news": nws, "event": ev,
                            "score": score,
                            "label": scorer.label(score["score"],
                                                  buy_th, sell_th)})
            print(f"[sig] {ticker}: {score['score']:+.0f} "
                  f"({score['parts']})", flush=True)
        except Exception as e:
            print(f"[skip] {ticker}: {e}", flush=True)
    if not results:
        print("[run] no tickers produced signals — writing empty run",
              flush=True)

    results.sort(key=lambda r: r["score"]["score"], reverse=True)

    # ── LLM second opinions (top-N only, advisory) ───────────────────
    for r in results[:advise_n]:
        try:
            r["advice"] = advisor.advise(
                r["ticker"], r["fund"].get("name", ""), r["score"],
                llm if llm.available() else None, buy_th, sell_th)
        except Exception:
            r["advice"] = {"action": "HOLD", "confidence": 0.5,
                           "rationale": "advisor failed", "source": "rule"}
    print(f"[run] LLM calls used: {budget.calls}/{budget.max_calls}",
          flush=True)

    # ── Valuation & risk gates ───────────────────────────────────────
    pv_before = broker.value(prices)
    prev = (state.get("run_history") or [{}])[-1].get("portfolio_value")
    day_pnl_pct = ((pv_before / prev - 1.0)
                   if prev and prev > 0 else 0.0)
    locked_today = state.get("locked_date") == today

    trades, skipped, notes = [], [], []
    if guards.kill_switch(day_pnl_pct, cfg) and not args.dry_run:
        for t in list(broker.positions):
            tr = broker.sell(t, broker.positions[t]["qty"],
                             prices.get(t) or 0, today)
            if tr:
                tr["reason"] = (f"kill switch: day P&L {day_pnl_pct:.2%} "
                                f"breached limit")
                trades.append(tr)
        state["locked_date"] = today
        locked_today = True
        notes.append(f"Daily loss limit hit ({day_pnl_pct:.2%}) — "
                     "flattened all positions, no new buys today.")

    # sells: holdings scoring at/below sell threshold
    held_scores = {r["ticker"]: r["score"]["score"] for r in results}
    if not args.dry_run and not locked_today:
        for t in list(broker.positions):
            s = held_scores.get(t)
            if s is not None and s <= sell_th:
                tr = broker.sell(t, broker.positions[t]["qty"],
                                 prices.get(t) or 0, today)
                if tr:
                    tr["reason"] = (f"score {s:+.0f} ≤ sell threshold "
                                    f"{sell_th:+.0f}")
                    trades.append(tr)

    # buys: top BUY labels within risk limits
    if not args.dry_run and not locked_today and \
            reg["regime"] != "NO_NEW_BUYS":
        max_pos = int(cfg.get("risk", {}).get("max_positions", 5))
        half = reg["regime"] == "CAUTIOUS"
        for r in results:
            if r["label"] != "BUY":
                continue
            t = r["ticker"]
            if t in broker.positions:
                skipped.append({"ticker": t, "score": r["score"]["score"],
                                "why": "already held"})
                continue
            if len(broker.positions) >= max_pos:
                skipped.append({"ticker": t, "score": r["score"]["score"],
                                "why": f"max {max_pos} positions reached"})
                continue
            pv_now = broker.value(prices)
            qty = guards.size_position(broker.cash, r["price"],
                                       r["tech"].get("atr", 0) or r["price"] * 0.02,
                                       pv_now, cfg, half=half)
            if qty <= 0:
                skipped.append({"ticker": t, "score": r["score"]["score"],
                                "why": "position size 0 (cash/ATR cap)"})
                continue
            adv = r.get("advice", {})
            tr = broker.buy(t, qty, r["price"], today)
            if tr:
                tr["reason"] = (f"score {r['score']['score']:+.0f} "
                                f"(LLM:{adv.get('action', '?')} "
                                f"{adv.get('confidence', 0):.2f})"
                                + (" [half-size]" if half else ""))
                trades.append(tr)
            else:
                skipped.append({"ticker": t, "score": r["score"]["score"],
                                "why": "insufficient cash after costs"})
    elif reg["regime"] == "NO_NEW_BUYS":
        notes.append(f"No new buys: {reg['reason']}")
    if locked_today and not notes:
        notes.append("No new buys: locked after kill-switch earlier today.")

    # ── Event-study update ───────────────────────────────────────────
    try:
        new_events = 0
        for r in results:
            for h in r["news"].get("material", []):
                if event_study.record_event(state["events"], r["ticker"],
                                            today, h):
                    new_events += 1
        done = event_study.update_completed(state["events"], price_cache,
                                            nifty)
        print(f"[run] events: +{new_events} new, {done} matured", flush=True)
    except Exception as e:
        print(f"[warn] event-study update failed: {e}", flush=True)

    # ── Persist ──────────────────────────────────────────────────────
    bd = broker.to_dict()
    pv_after = broker.value(prices)
    lu = state.get("llm_usage", {})
    lu["calls"] = lu.get("calls", 0) + budget.calls
    lu["prompt_tokens"] = lu.get("prompt_tokens", 0) + budget.prompt_tokens
    lu["completion_tokens"] = (lu.get("completion_tokens", 0)
                               + budget.completion_tokens)
    lu["runs"] = lu.get("runs", 0) + 1
    state.update({"cash": bd["cash"], "positions": bd["positions"],
                  "llm_usage": lu})
    state["trades"].extend(trades)
    state["run_history"].append({
        "date": today, "portfolio_value": pv_after, "cash": bd["cash"],
        "n_positions": len(bd["positions"]), "regime": reg["regime"],
        "trades": len(trades), "llm_calls": budget.calls,
        "day_pnl_pct": round(day_pnl_pct * 100, 2), "dry_run": args.dry_run})
    if not args.dry_run:
        ok = store.save(state)
        print(f"[run] state saved: {ok}", flush=True)
    else:
        print("[run] dry-run: state NOT saved", flush=True)

    # ── Report + notify ──────────────────────────────────────────────
    positions_rpt = []
    for t, pos in bd["positions"].items():
        mp = prices.get(t, pos["avg_price"])
        up = (mp / pos["avg_price"] - 1.0) * 100 if pos["avg_price"] else 0
        positions_rpt.append({"ticker": t, "qty": pos["qty"],
                              "avg_price": pos["avg_price"],
                              "mkt_price": mp, "unreal_pct": up})
    bsum = budget.summary()
    bsum["provider"] = llm.provider_used or "none"
    ctx = {"date": today, "regime": reg, "portfolio_value": pv_after,
           "day_pnl_pct": round(day_pnl_pct * 100, 2), "cash": bd["cash"],
           "positions": positions_rpt, "trades": trades,
           "skipped": skipped, "llm": bsum, "notes": notes}
    text = report_mod.build(ctx)
    print("\n" + text + "\n", flush=True)

    if not args.dry_run:
        sent = False
        try:
            if tg.configured():
                sent = tg.send(text)
                print(f"[notify] telegram: {sent}", flush=True)
        except Exception as e:
            print(f"[warn] telegram failed: {e}", flush=True)
        try:
            if email_notify.configured() and not sent:
                sent = email_notify.send(
                    f"Bharat Trader daily report ({today})", text)
                print(f"[notify] email: {sent}", flush=True)
        except Exception as e:
            print(f"[warn] email failed: {e}", flush=True)
        if not sent:
            print("[notify] no channel configured/succeeded — "
                  "see README to set up Telegram.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
