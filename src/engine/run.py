"""Bharat Trader — daily paper-trading engine (v2).

Two-stage pipeline over a 500-ticker Nifty 500 universe:
  Stage 0: ONE batch yfinance download (10y, threads) reused for everything.
  Stage 1 (cheap, all tickers): technical + 10y-statistical-memory screen → rank.
  Stage 2 (top 15 + current holdings): news sentiment, fundamentals
           (sector-lens adjusted), sector-relative score, event-study bias →
           final deterministic score.
  Then: LLM second opinion (advisory only, top-3, ≤15 calls) → risk gates →
  rebalance → event-study update → save state → research files → report →
  notify.

The deterministic score is the ONLY thing the order path uses. The LLM
may add commentary; if it fails or no keys are set, everything still runs.
Every external call is failure-safe and recorded in the health tracker.

Usage:
  python -m src.engine.run            # full run (saves state, notifies)
  python -m src.engine.run --dry-run  # analysis only, no save/trade/notify
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import yaml

from src.agents import (advisor, event_study, fundamental, longterm,
                        news_agent, scorer, sector, technical)
from src.broker.paper import PaperBroker
from src.data import market, news
from src.data.health import HealthTracker
from src.llm.client import LLMClient, LLMBudget
from src.notify import email as email_notify
from src.notify import report as report_mod
from src.notify import research as research_mod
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


def _parse_universe(raw: list) -> tuple[list[str], dict[str, str]]:
    """Accept [{ticker, sector}] or legacy [ticker-str]."""
    tickers, sectors = [], {}
    for u in raw or []:
        try:
            if isinstance(u, dict):
                t = str(u.get("ticker", "")).strip()
                s = str(u.get("sector", "") or "unknown").strip() or "unknown"
            else:
                t, s = str(u).strip(), "unknown"
            if t and t not in tickers:
                tickers.append(t)
                sectors[t] = s
        except Exception:
            continue
    return tickers, sectors


def _llm_fallback_notes(llm: LLMClient) -> list[str]:
    notes, seen = [], set()
    for a in getattr(llm, "attempts", []) or []:
        p = a.get("provider", "?")
        key = (p, a.get("ok"))
        if key in seen:
            continue
        seen.add(key)
        if a.get("ok"):
            notes.append(f"{p}: ok")
        else:
            notes.append(f"{p}: failed ({a.get('reason', '?')})")
    return notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="analyze only; do not save state, trade, or notify")
    args = ap.parse_args(argv)

    cfg = load_config()
    capital = float(cfg.get("capital", 100000.0))
    tickers, sectors = _parse_universe(cfg.get("universe", []))
    scoring_cfg = cfg.get("scoring", {})
    weights = scoring_cfg.get("weights")
    buy_th = float(scoring_cfg.get("buy_threshold", 30.0))
    sell_th = float(scoring_cfg.get("sell_threshold", -25.0))
    outlets = cfg.get("outlets", {})
    primary, secondary = outlets.get("primary", []), outlets.get("secondary", [])
    company_kw = cfg.get("company_keywords", {}) or {}
    data_cfg = cfg.get("data", {}) or {}
    long_period = str(data_cfg.get("long_period", "10y"))
    fallback_period = str(data_cfg.get("fallback_period", "5y"))
    min_cov = float(data_cfg.get("min_batch_coverage", 0.5))
    stage2_n = int(data_cfg.get("stage2_top_n", 15))
    info_sleep = float(data_cfg.get("info_sleep_s", 0.5))

    today = _today()
    print(f"[run] date(IST)={today} dry_run={args.dry_run} "
          f"universe={len(tickers)}", flush=True)

    health = HealthTracker()
    errors: list[str] = []

    state = store.load(capital)
    broker = PaperBroker(state.get("cash", capital),
                         state.get("positions", {}))

    # ── LLM (advisory only) ──────────────────────────────────────────
    llm_cfg = cfg.get("llm", {})
    budget = LLMBudget(llm_cfg.get("max_calls_per_run", 15))
    llm = LLMClient(budget,
                    groq_model=llm_cfg.get("groq_model",
                                           "openai/gpt-oss-20b"),
                    groq_reasoning_effort=llm_cfg.get("groq_reasoning_effort",
                                                      "medium"),
                    groq_max_tokens=int(llm_cfg.get("groq_max_tokens", 1500)),
                    gemini_model=llm_cfg.get("gemini_model",
                                             "gemini-2.5-flash-lite"),
                    temperature=float(llm_cfg.get("temperature", 0.0)))
    advise_n = int(llm_cfg.get("advise_top_n", 3))
    print(f"[run] LLM available={llm.available()} budget={budget.max_calls}",
          flush=True)

    # ── Groq connectivity probe (1 budgeted call) ─────────────────────
    # Definitive groq ✓/✗ in the health report even on days the advisor
    # makes zero calls (e.g. regime gate blocks all buys). Skipped for
    # dry runs so local testing never spends API calls.
    if not args.dry_run and os.environ.get("GROQ_API_KEY"):
        try:
            groq_ok = llm.probe_groq()
        except Exception:
            groq_ok = False
        probe_reason = ""
        for a in reversed(llm.attempts):
            if (a.get("provider") == "groq"
                    and str(a.get("reason", "")).startswith("probe:")):
                probe_reason = str(a.get("reason", ""))[len("probe:"):].strip()
                break
        health.record("llm_groq", bool(groq_ok),
                      item="connectivity probe", reason=probe_reason)
        print(f"[run] groq probe: {'OK' if groq_ok else 'FAILED'}"
              + (f" ({probe_reason})" if probe_reason and not groq_ok else ""),
              flush=True)

    # ── Stage 0: ONE batch download for the whole universe ──────────
    batch: dict = {}
    period_used = long_period
    fb_used: set = set()
    try:
        batch, meta = market.fetch_batch(tickers + ["^NSEI"],
                                         period=long_period,
                                         fallback_period=fallback_period)
        fb_used = set(meta.get("fallback_used", []))
        have = sum(1 for t in tickers
                   if not batch.get(t, {}).empty
                   if hasattr(batch.get(t, {}), "empty"))
        cov = have / max(1, len(tickers))
        print(f"[data] batch {long_period}: {have}/{len(tickers)} tickers "
              f"({cov:.0%} coverage)", flush=True)
        if fb_used:
            print(f"[data] 5y fallback rescued: {sorted(fb_used)}", flush=True)
        if cov < min_cov:
            print(f"[data] coverage {cov:.0%} < {min_cov:.0%} — "
                  f"retrying with {fallback_period}", flush=True)
            batch, meta = market.fetch_batch(
                tickers + ["^NSEI"], period=fallback_period,
                fallback_period="")
            period_used = fallback_period
    except Exception as e:
        errors.append(f"batch download failed: {e}")
        batch = {}
    for t in tickers:
        df = batch.get(t)
        ok = df is not None and hasattr(df, "empty") and not df.empty
        reason = ""
        if not ok:
            reason = f"no price data ({period_used})"
        elif t in fb_used:
            reason = "10y empty — 5y fallback used"
        health.record("yfinance", ok, item=t, reason=reason)

    prices = {t: df for t, df in batch.items()
              if t != "^NSEI" and df is not None
              and hasattr(df, "empty") and not df.empty}
    nifty_df = batch.get("^NSEI")
    nifty_now = market.latest_close(nifty_df)
    if (nifty_df is None or nifty_df.empty) and prices:
        health.record("yfinance", False, item="^NSEI",
                      reason="no index data")
        errors.append("^NSEI missing from batch — regime will be cautious")

    # ── Regime ───────────────────────────────────────────────────────
    vix_df = market.fetch_daily("^INDIAVIX", period="5d")
    vix = market.latest_close(vix_df)
    health.record("yfinance", vix is not None, item="^INDIAVIX",
                  reason="" if vix is not None else "no VIX data")
    nifty_close = (nifty_df["Close"] if nifty_df is not None
                   and not nifty_df.empty else None)
    # NIFTY trend-strength for the graduated regime filter (v3)
    nifty_adx = nifty_pdi = nifty_mdi = None
    try:
        if nifty_df is not None and not nifty_df.empty and len(nifty_df) >= 60:
            _adx, _pdi, _mdi = technical.adx_dmi(nifty_df)
            nifty_adx = float(_adx.iloc[-1])
            nifty_pdi = float(_pdi.iloc[-1])
            nifty_mdi = float(_mdi.iloc[-1])
    except Exception:
        pass
    reg = guards.regime(nifty_close, vix, cfg, nifty_adx, nifty_pdi, nifty_mdi)
    print(f"[run] regime={reg['regime']} ({reg['reason']})", flush=True)
    # CAUTIOUS regime demands a higher buy bar (stricter label threshold)
    cautious_bar = float(scoring_cfg.get("cautious_extra_bar", 15.0))
    eff_buy_th = buy_th + (cautious_bar if reg["regime"] == "CAUTIOUS" else 0.0)

    # ── Stage 1: cheap screen (technical + longterm) on ALL tickers ──
    # Relative strength vs NIFTY (126d ROC ratio), ranked cross-sectionally.
    rs_raw: dict[str, float] = {}
    try:
        if nifty_close is not None and len(nifty_close) >= 130:
            nroc = float(nifty_close.iloc[-1] / nifty_close.iloc[-127] - 1.0)
            for t in tickers:
                df = prices.get(t)
                try:
                    if df is None or df.empty or len(df) < 130:
                        continue
                    c = df["Close"].astype(float)
                    sroc = float(c.iloc[-1] / c.iloc[-127] - 1.0)
                    rs_raw[t] = sroc - nroc  # excess ROC vs index
                except Exception:
                    continue
    except Exception:
        rs_raw = {}
    if rs_raw:
        order = sorted(rs_raw, key=rs_raw.get)
        rs_rank = {t: (i + 1) / len(order) for i, t in enumerate(order)}
    else:
        rs_rank = {}
    print(f"[run] RS-vs-NIFTY ranked for {len(rs_rank)} tickers", flush=True)

    stage1 = []
    skipped_illiquid: list[str] = []
    min_turnover = float(cfg.get("risk", {}).get("min_avg_turnover_inr", 0) or 0)
    for t in tickers:
        df = prices.get(t)
        if df is None or df.empty or len(df) < 60:
            health.record("yfinance", False, item=t,
                          reason="insufficient history for stage 1")
            continue
        if min_turnover > 0:
            # Liquidity filter for new buys: 20-day avg daily turnover.
            # Held positions are always allowed to exit (checked in the
            # sell path, not here), so this never traps the book.
            if guards.avg_turnover(df) < min_turnover:
                skipped_illiquid.append(t)
                continue
        try:
            tech = technical.analyze(df)
            lt = longterm.analyze(df)
            lt_signed = (float(lt.get("score", 50.0)) - 50.0) * 2.0
            s1 = 0.65 * float(tech.get("score", 0.0)) + 0.35 * lt_signed
            stage1.append({"ticker": t, "sector": sectors.get(t, "unknown"),
                           "price": market.latest_close(df),
                           "tech": tech, "longterm": lt,
                           "rs_pct": round(rs_rank.get(t, 0.5), 3),
                           "stage1": round(s1, 1)})
        except Exception as e:
            errors.append(f"stage1 {t}: {e}")
    stage1.sort(key=lambda r: r["stage1"], reverse=True)
    print(f"[run] stage 1 screened {len(stage1)} tickers "
          f"({len(skipped_illiquid)} skipped: turnover < "
          f"₹{min_turnover:,.0f})", flush=True)

    # Stage-2 shortlist: top-N of stage 1 + anything currently held
    shortlist, seen = [], set()
    for r in stage1[:stage2_n]:
        shortlist.append(r); seen.add(r["ticker"])
    for t in broker.positions:
        if t not in seen and t in prices:
            base = next((r for r in stage1 if r["ticker"] == t), None)
            if base:
                shortlist.append(base); seen.add(t)
    print(f"[run] stage 2 shortlist: {len(shortlist)} tickers", flush=True)

    # ── Stage 2: expensive per-ticker analysis ──────────────────────
    # General Indian market feeds: fetched ONCE per run, then filtered
    # per ticker by company keywords (Google News queries stay per-ticker).
    print("[news] fetching general market feeds (once per run)…", flush=True)
    general_heads = news.fetch_general_feeds(health)
    print(f"[news] {len(general_heads)} general headlines", flush=True)

    results = []
    for r in shortlist:
        t = r["ticker"]
        stag = sectors.get(t, "unknown")
        df = prices[t]
        try:
            sec = sector.analyze(t, stag, prices, sectors)

            info: dict = {}
            for attempt in (1, 2):
                info = market.fetch_info(t)
                if info:
                    break
                time.sleep(0.5)
            health.record("yfinance", bool(info), item=t,
                          reason="" if info else "info empty after retry")
            if info_sleep:
                time.sleep(info_sleep)
            fund = fundamental.analyze(info, stag)

            qname = (fund.get("name") or t.split(".")[0]).strip()
            terms = sector.sector_news_terms(stag)[:2]
            query = f"{qname} stock NSE" + \
                (" " + " ".join(terms) if terms else "")
            heads_gn = news.fetch_headlines(query, primary, secondary)
            health.record("news", bool(heads_gn), item=t,
                          reason="" if heads_gn else "no Google News headlines")
            heads_gen = news.filter_by_keywords(
                general_heads, company_kw.get(t, []))
            heads = news.dedup(heads_gn + heads_gen)
            nws = news_agent.analyze(heads)

            ev = event_study.bias_for(t, nws.get("material", []),
                                      state.get("events", []))
            score = scorer.combine(r["tech"], r["longterm"], fund, nws,
                                   ev, sec, weights)
            results.append({"ticker": t, "sector": stag,
                            "price": r["price"], "tech": r["tech"],
                            "longterm": r["longterm"],
                            "sector_analysis": sec,
                            "fund": fund, "news": nws, "event": ev,
                            "score": score,
                            "label": scorer.label(score["score"],
                                                  eff_buy_th, sell_th)})
            print(f"[sig] {t} [{stag}]: {score['score']:+.0f} "
                  f"({score['parts']})", flush=True)
        except Exception as e:
            errors.append(f"stage2 {t}: {e}")
            print(f"[skip] {t}: {e}", flush=True)
    if not results:
        print("[run] no tickers produced signals — writing empty run",
              flush=True)
    results.sort(key=lambda x: x["score"]["score"], reverse=True)

    # ── LLM second opinions (top-N only, advisory) ───────────────────
    for x in results[:advise_n]:
        try:
            x["advice"] = advisor.advise(
                x["ticker"], x["fund"].get("name", ""), x["score"],
                llm if llm.available() else None, eff_buy_th, sell_th)
        except Exception:
            x["advice"] = {"action": "HOLD", "confidence": 0.5,
                           "rationale": "advisor failed", "source": "rule"}
    print(f"[run] LLM calls used: {budget.calls}/{budget.max_calls}",
          flush=True)
    for a in llm.attempts:
        if str(a.get("reason", "")).startswith("probe:"):
            continue  # connectivity probe already recorded at startup
        health.record("llm_" + str(a.get("provider", "?")),
                      bool(a.get("ok")), item="advisory",
                      reason=str(a.get("reason", "")))
    fb_notes = _llm_fallback_notes(llm)

    # ── Valuation & risk gates ───────────────────────────────────────
    price_map = {r["ticker"]: r["price"] for r in results}
    price_map.update({t: market.latest_close(df)
                      for t, df in prices.items()})
    pv_before = broker.value(price_map)
    prev = (state.get("run_history") or [{}])[-1].get("portfolio_value")
    day_pnl_pct = ((pv_before / prev - 1.0)
                   if prev and prev > 0 else 0.0)
    locked_today = state.get("locked_date") == today

    trades, skipped, notes = [], [], []
    if guards.kill_switch(day_pnl_pct, cfg) and not args.dry_run:
        for t in list(broker.positions):
            tr = broker.sell(t, broker.positions[t]["qty"],
                             price_map.get(t) or 0, today)
            if tr:
                tr["reason"] = (f"kill switch: day P&L {day_pnl_pct:.2%} "
                                f"breached limit")
                trades.append(tr)
        state["locked_date"] = today
        locked_today = True
        notes.append(f"Daily loss limit hit ({day_pnl_pct:.2%}) — "
                     "flattened all positions, no new buys today.")

    held_scores = {r["ticker"]: r["score"]["score"] for r in results}
    held_tech = {r["ticker"]: r["tech"] for r in results}
    if not args.dry_run and not locked_today:
        for t in list(broker.positions):
            s = held_scores.get(t)
            tech_h = held_tech.get(t) or {}
            ch_stop = tech_h.get("chandelier_stop")
            px_now = price_map.get(t) or 0
            ch_hit = (ch_stop is not None and px_now > 0
                      and px_now < ch_stop)
            if (s is not None and s <= sell_th) or ch_hit:
                tr = broker.sell(t, broker.positions[t]["qty"],
                                 px_now, today)
                if tr:
                    tr["reason"] = (f"Chandelier stop {ch_stop:.0f} hit"
                                    if ch_hit else
                                    f"score {s:+.0f} ≤ sell threshold "
                                    f"{sell_th:+.0f}")
                    trades.append(tr)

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
            if half:
                # Cautious regime: only names beating the index get capital
                rs_pct = next((x.get("rs_pct", 0.5) for x in stage1
                               if x["ticker"] == t), 0.5)
                if rs_pct < 0.5:
                    skipped.append(
                        {"ticker": t, "score": r["score"]["score"],
                         "why": f"cautious regime: RS-vs-NIFTY "
                                f"pctile {rs_pct:.2f} < 0.50"})
                    continue
            pv_now = broker.value(price_map)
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
        done = event_study.update_completed(state["events"], prices,
                                            nifty_df)
        print(f"[run] events: +{new_events} new, {done} matured", flush=True)
    except Exception as e:
        errors.append(f"event-study update failed: {e}")
        print(f"[warn] event-study update failed: {e}", flush=True)

    # ── Persist ──────────────────────────────────────────────────────
    bd = broker.to_dict()
    pv_after = broker.value(price_map)
    lu = state.get("llm_usage", {})
    lu["calls"] = lu.get("calls", 0) + budget.calls
    lu["prompt_tokens"] = lu.get("prompt_tokens", 0) + budget.prompt_tokens
    lu["completion_tokens"] = (lu.get("completion_tokens", 0)
                               + budget.completion_tokens)
    lu["runs"] = lu.get("runs", 0) + 1
    state.update({"cash": bd["cash"], "positions": bd["positions"],
                  "llm_usage": lu, "health": health.summary()})
    if "inception_nifty" not in state and nifty_now:
        state["inception_nifty"] = round(nifty_now, 2)
    state["trades"].extend(trades)
    state["run_history"].append({
        "date": today, "portfolio_value": pv_after, "cash": bd["cash"],
        "n_positions": len(bd["positions"]), "regime": reg["regime"],
        "trades": len(trades), "llm_calls": budget.calls,
        "day_pnl_pct": round(day_pnl_pct * 100, 2),
        "nifty": round(nifty_now, 2) if nifty_now else None,
        "universe": len(tickers), "stage1": len(stage1),
        "dry_run": args.dry_run})

    # ── Research files (real runs only) ──────────────────────────────
    research_status = {}
    if not args.dry_run:
        ok = store.save(state)
        print(f"[run] state saved: {ok}", flush=True)
        ranked_ctx = [{"ticker": r["ticker"], "sector": r["sector"],
                       "score": r["score"]["score"], "label": r["label"],
                       "parts": r["score"]["parts"]}
                      for r in results]
        positions_rpt = []
        for t, pos in bd["positions"].items():
            mp = price_map.get(t, pos["avg_price"])
            up = (mp / pos["avg_price"] - 1.0) * 100 if pos["avg_price"] else 0
            positions_rpt.append({"ticker": t, "qty": pos["qty"],
                                  "avg_price": pos["avg_price"],
                                  "mkt_price": mp, "unreal_pct": up})
        bsum = budget.summary()
        bsum["provider"] = llm.provider_used or "none"
        bsum["fallbacks"] = fb_notes
        rctx = {"date": today, "regime": reg, "ranked": ranked_ctx,
                "trades": trades, "positions": positions_rpt,
                "portfolio_value": pv_after,
                "day_pnl_pct": round(day_pnl_pct * 100, 2),
                "cash": bd["cash"], "health": health.summary(),
                "llm": bsum, "notes": notes, "errors": errors,
                "jsonl": {"date": today, "regime": reg["regime"],
                          "n_tickers": len(tickers), "stage1": len(stage1),
                          "scores": {r["ticker"]: r["score"]["score"]
                                     for r in results},
                          "trades": trades, "portfolio_value": pv_after,
                          "day_pnl_pct": round(day_pnl_pct * 100, 2),
                          "health": health.summary(), "llm": bsum,
                          "errors": errors}}
        research_status = research_mod.write_all(store.repo_root(), rctx,
                                                 state, nifty_now)
        print(f"[run] research files: {research_status}", flush=True)
    else:
        print("[run] dry-run: state NOT saved, research NOT written",
              flush=True)

    # ── Report + notify ──────────────────────────────────────────────
    positions_rpt = []
    for t, pos in bd["positions"].items():
        mp = price_map.get(t, pos["avg_price"])
        up = (mp / pos["avg_price"] - 1.0) * 100 if pos["avg_price"] else 0
        positions_rpt.append({"ticker": t, "qty": pos["qty"],
                              "avg_price": pos["avg_price"],
                              "mkt_price": mp, "unreal_pct": up})
    bsum = budget.summary()
    bsum["provider"] = llm.provider_used or "none"
    bsum["fallbacks"] = fb_notes
    ranked_rpt = [{"ticker": r["ticker"], "sector": r["sector"],
                   "score": r["score"]["score"], "label": r["label"]}
                  for r in results]
    ctx = {"date": today, "regime": reg, "portfolio_value": pv_after,
           "day_pnl_pct": round(day_pnl_pct * 100, 2), "cash": bd["cash"],
           "positions": positions_rpt, "trades": trades,
           "skipped": skipped, "ranked": ranked_rpt,
           "health": health.summary(), "llm": bsum, "notes": notes}
    text = report_mod.build(ctx)
    print("\n" + text + "\n", flush=True)

    if not args.dry_run:
        sent = False
        try:
            if tg.configured():
                sent = tg.send(text)
                print(f"[notify] telegram: {sent}", flush=True)
        except Exception as e:
            errors.append(f"telegram exception: {e}")
            print(f"[warn] telegram failed: {e}", flush=True)
        health.record("telegram", sent, item="daily report",
                      reason="" if sent else "send returned False")
        try:
            if email_notify.configured() and not sent:
                sent = email_notify.send(
                    f"Bharat Trader daily report ({today})", text)
                print(f"[notify] email: {sent}", flush=True)
        except Exception as e:
            errors.append(f"email exception: {e}")
            print(f"[warn] email failed: {e}", flush=True)
        health.record("email", sent, item="daily report",
                      reason="" if sent else "not configured/failed")
        if not sent:
            print("[notify] no channel configured/succeeded — "
                  "see README to set up Telegram.", flush=True)
        # re-save so the notify outcome lands in state too
        state["health"] = health.summary()
        store.save(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
