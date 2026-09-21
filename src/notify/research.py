"""Research/audit files — the dataset for future improvement work.

Every non-dry run writes three artifacts under research/:
  daily-log.md    APPEND — dated human-readable entry: regime, ranked table
                  (top 15 with component sub-scores), trades + rationale,
                  positions, portfolio value, day P&L, data-health summary,
                  LLM usage, errors.
  performance.md  REWRITE — cumulative: equity-curve table, total return vs
                  NIFTY buy-and-hold since inception, win rate, trade counts,
                  best/worst closed trades, cumulative LLM tokens.
  runs.jsonl      APPEND — one JSON line per run (machine-readable).

All file ops are wrapped in try/except: research must never break the run.
The workflow commits research/ back to the repo alongside data/state.json.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

LOG_MD = "daily-log.md"
PERF_MD = "performance.md"
RUNS_JSONL = "runs.jsonl"


def research_dir(repo_root: Path) -> Path:
    d = Path(repo_root) / "research"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _inr(x) -> str:
    try:
        return f"₹{float(x):,.0f}"
    except Exception:
        return "₹0"


def _pct(x) -> str:
    try:
        return f"{float(x):+.2f}%"
    except Exception:
        return "n/a"


def _health_lines(health: dict) -> list[str]:
    L = []
    for src, h in (health or {}).items():
        ok, failed = int(h.get("ok", 0)), int(h.get("failed", 0))
        mark = "✓" if failed == 0 and ok > 0 else ("✗" if failed else "–")
        items = h.get("items", []) or []
        extra = ""
        if items:
            shown = ", ".join(items[:5])
            extra = f" — failed: {shown}" + \
                (f" +{len(items) - 5} more" if len(items) > 5 else "")
        L.append(f"  {mark} {src}: ok={ok} failed={failed}{extra}")
    return L or ["  (no health data)"]


def append_daily_log(repo_root: Path, ctx: dict) -> bool:
    """ctx keys: date, regime, ranked(list), trades, positions, portfolio_value,
    day_pnl_pct, cash, health, llm, notes, errors. Never raises."""
    try:
        d = research_dir(repo_root)
        p = d / LOG_MD
        if not p.exists():
            p.write_text(
                "# Bharat Trader — daily research log\n\n"
                "One entry per run. Source of truth for later analysis and "
                "strategy tuning. Generated automatically; do not hand-edit.\n\n",
                encoding="utf-8")
        L: list[str] = []
        L.append(f"## {ctx.get('date', '?')}")
        L.append("")
        reg = ctx.get("regime", {}) or {}
        L.append(f"**Regime:** {reg.get('regime', '?')} — {reg.get('reason', '')}")
        L.append(f"**Portfolio:** {_inr(ctx.get('portfolio_value', 0))} | "
                 f"Day P&L: {_pct(ctx.get('day_pnl_pct'))} | "
                 f"Cash: {_inr(ctx.get('cash', 0))}")
        L.append("")
        L.append("### Ranked (top 15, stage-2 shortlist)")
        L.append("")
        L.append("| # | Ticker | Sector | Score | Label | Tech | LT | Fund | News | Event |")
        L.append("|---|--------|--------|-------|-------|------|----|------|------|-------|")
        for i, r in enumerate((ctx.get("ranked") or [])[:15], 1):
            parts = r.get("parts", {}) or {}
            L.append(
                f"| {i} | {r.get('ticker', '?')} | {r.get('sector', '?')} | "
                f"{r.get('score', 0):+.0f} | {r.get('label', '?')} | "
                f"{parts.get('technical', 0):+.0f} | {parts.get('longterm', 0):+.0f} | "
                f"{parts.get('fundamental', 0):+.0f} | {parts.get('news', 0):+.0f} | "
                f"{parts.get('event', 0):+.0f} |")
        L.append("")
        L.append("### Trades executed")
        trs = ctx.get("trades") or []
        if not trs:
            L.append("(none)")
        for t in trs:
            L.append(f"- {t.get('date')}: {t.get('side')} {t.get('qty')} "
                     f"{t.get('ticker')} @ {_inr(t.get('price'))} — "
                     f"{t.get('reason', '')}")
        L.append("")
        L.append("### Positions")
        poss = ctx.get("positions") or []
        if not poss:
            L.append("(none)")
        for x in poss:
            L.append(f"- {x.get('ticker')}: {x.get('qty')} @ "
                     f"{_inr(x.get('avg_price'))} → {_inr(x.get('mkt_price'))} "
                     f"({x.get('unreal_pct', 0):+.1f}%)")
        L.append("")
        L.append("### Data & API health")
        L.extend(_health_lines(ctx.get("health")))
        L.append("")
        llm = ctx.get("llm", {}) or {}
        L.append(f"**LLM:** {llm.get('calls', 0)}/{llm.get('max_calls', 0)} calls, "
                 f"~{llm.get('total_tokens', 0)} tokens, "
                 f"provider={llm.get('provider', 'none')}")
        fb = llm.get("fallbacks") or []
        if fb:
            L.append("Fallbacks/failures: " + "; ".join(fb))
        errs = ctx.get("errors") or []
        if errs:
            L.append("")
            L.append("### Errors")
            for e in errs[:10]:
                L.append(f"- {e}")
        notes = ctx.get("notes") or []
        if notes:
            L.append("")
            for n in notes:
                L.append(f"> ⚠️ {n}")
        L.append("")
        L.append("---")
        L.append("")
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n".join(L))
        return True
    except Exception:
        return False


def _closed_trades(trades: list[dict]) -> list[dict]:
    return [t for t in (trades or []) if t.get("side") == "SELL"
            and t.get("pnl") is not None]


def rewrite_performance(repo_root: Path, state: dict,
                        nifty_now: float | None) -> bool:
    """Rewrite research/performance.md from state. Never raises."""
    try:
        d = research_dir(repo_root)
        hist = state.get("run_history", []) or []
        trades = state.get("trades", []) or []
        lu = state.get("llm_usage", {}) or {}

        L: list[str] = []
        L.append("# Bharat Trader — cumulative performance")
        L.append("")
        L.append(f"_Updated {datetime.now(IST).strftime('%Y-%m-%d %H:%M IST')}. "
                 "Paper trading for research — not financial advice._")
        L.append("")
        L.append("## Equity curve")
        L.append("")
        L.append("| Date | Portfolio | Day P&L | Cum. return | Regime | Trades |")
        L.append("|------|-----------|---------|-------------|--------|--------|")
        first_pv = None
        for h in hist[-60:]:  # last 60 runs keep the file readable
            pv = h.get("portfolio_value")
            if first_pv is None and pv:
                first_pv = pv
            cum = ((pv / first_pv - 1.0) * 100) if first_pv else 0.0
            L.append(f"| {h.get('date', '?')} | {_inr(pv)} | "
                     f"{_pct(h.get('day_pnl_pct'))} | {cum:+.2f}% | "
                     f"{h.get('regime', '?')} | {h.get('trades', 0)} |")
        L.append("")

        # NIFTY buy-and-hold benchmark since inception
        L.append("## vs NIFTY buy-and-hold (since inception)")
        try:
            inception_nifty = (state.get("inception_nifty")
                               or (hist[0].get("nifty") if hist else None))
            if inception_nifty and nifty_now and first_pv and hist:
                nifty_ret = (nifty_now / inception_nifty - 1.0) * 100
                ours = (hist[-1].get("portfolio_value", first_pv)
                        / first_pv - 1.0) * 100
                L.append(f"- NIFTY: {nifty_ret:+.2f}% | "
                         f"Bharat Trader: {ours:+.2f}% | "
                         f"Excess: {ours - nifty_ret:+.2f}%")
            else:
                L.append("- Benchmark data not yet available "
                         "(needs ≥2 runs with index data).")
        except Exception:
            L.append("- Benchmark computation failed.")
        L.append("")

        closed = _closed_trades(trades)
        wins = [t for t in closed if (t.get("pnl") or 0) > 0]
        L.append("## Trade stats")
        L.append(f"- Closed trades: {len(closed)} | "
                 f"Win rate: {(len(wins) / len(closed) * 100):.1f}%"
                 if closed else "- Closed trades: 0")
        if closed:
            pnls = sorted((t.get("pnl") or 0 for t in closed))
            best = max(closed, key=lambda t: t.get("pnl") or 0)
            worst = min(closed, key=lambda t: t.get("pnl") or 0)
            L.append(f"- Total realized P&L: {_inr(sum(pnls))}")
            L.append(f"- Best: {best.get('ticker')} {_inr(best.get('pnl'))} "
                     f"({best.get('date')})")
            L.append(f"- Worst: {worst.get('ticker')} {_inr(worst.get('pnl'))} "
                     f"({worst.get('date')})")
        L.append(f"- Open positions: {len(state.get('positions', {}) or {})}")
        L.append(f"- Cumulative LLM tokens: ~{lu.get('prompt_tokens', 0) + lu.get('completion_tokens', 0):,} "
                 f"({lu.get('calls', 0)} calls over {lu.get('runs', 0)} runs)")
        L.append("")
        (d / PERF_MD).write_text("\n".join(L), encoding="utf-8")
        return True
    except Exception:
        return False


def append_run_jsonl(repo_root: Path, record: dict) -> bool:
    """Append one JSON line per run. Never raises."""
    try:
        d = research_dir(repo_root)
        with open(d / RUNS_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False,
                               default=str) + "\n")
        return True
    except Exception:
        return False


def write_all(repo_root: Path, ctx: dict, state: dict,
              nifty_now: float | None) -> dict:
    """Write all three research artifacts. Returns {file: ok}. Never raises."""
    out = {}
    try:
        out["daily-log.md"] = append_daily_log(repo_root, ctx)
    except Exception:
        out["daily-log.md"] = False
    try:
        out["performance.md"] = rewrite_performance(repo_root, state,
                                                    nifty_now)
    except Exception:
        out["performance.md"] = False
    try:
        out["runs.jsonl"] = append_run_jsonl(repo_root, ctx.get("jsonl", {}))
    except Exception:
        out["runs.jsonl"] = False
    return out
