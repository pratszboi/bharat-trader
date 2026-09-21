"""Daily report builder — plain markdown, safe for Telegram & email.

Includes a "Data & API health" section so every source failure is visible.
The ranked table is capped at 8 rows to keep the Telegram message under
the 4000-char limit (telegram.py chunks, but shorter is kinder).
"""
from __future__ import annotations

MAX_RANKED_ROWS = 8
MAX_FAILED_ITEMS = 5


def _inr(x) -> str:
    try:
        return f"₹{float(x):,.0f}"
    except Exception:
        return "₹0"


def _health_section(health: dict) -> list[str]:
    L = ["", "Data & API health:"]
    if not health:
        L.append("  (no health data)")
        return L
    for src, h in health.items():
        try:
            ok, failed = int(h.get("ok", 0)), int(h.get("failed", 0))
        except Exception:
            ok, failed = 0, 0
        mark = "✓" if failed == 0 and ok > 0 else ("✗" if failed else "–")
        items = h.get("items", []) or []
        extra = ""
        if items:
            shown = ", ".join(str(i) for i in items[:MAX_FAILED_ITEMS])
            extra = f" — {shown}" + \
                (f" +{len(items) - MAX_FAILED_ITEMS} more"
                 if len(items) > MAX_FAILED_ITEMS else "")
        L.append(f"  {mark} {src}: ok={ok} failed={failed}{extra}")
    return L


def build(ctx: dict) -> str:
    """ctx keys: date, regime, portfolio_value, day_pnl_pct, cash,
    positions(list), trades(list), skipped(list), ranked(list),
    health(dict), llm(dict), notes(list). Never raises."""
    try:
        L: list[str] = []
        d = ctx.get("date", "?")
        pv = ctx.get("portfolio_value", 0.0)
        pnl = ctx.get("day_pnl_pct")
        pnl_s = f"{pnl:+.2f}%" if pnl is not None else "n/a"
        L.append(f"📊 Bharat Trader — daily report ({d})")
        L.append("")
        reg = ctx.get("regime", {})
        L.append(f"Regime: {reg.get('regime', '?')} — {reg.get('reason', '')}")
        L.append(f"Portfolio: {_inr(pv)}  |  Day P&L: {pnl_s}  |  "
                 f"Cash: {_inr(ctx.get('cash', 0))}")
        L.append("")

        ranked = ctx.get("ranked", []) or []
        if ranked:
            L.append("Top signals:")
            for r in ranked[:MAX_RANKED_ROWS]:
                L.append(f"  • {r.get('ticker')} [{r.get('sector', '?')}] "
                         f"{r.get('score', 0):+.0f} ({r.get('label', '?')})")
            if len(ranked) > MAX_RANKED_ROWS:
                L.append(f"  … +{len(ranked) - MAX_RANKED_ROWS} more "
                         "in research/daily-log.md")
            L.append("")

        L.append("Positions:")
        poss = ctx.get("positions", []) or []
        if not poss:
            L.append("  (none)")
        for p in poss:
            L.append(f"  • {p.get('ticker')}: {p.get('qty')} @ "
                     f"{_inr(p.get('avg_price'))} → {_inr(p.get('mkt_price'))} "
                     f"({p.get('unreal_pct', 0):+.1f}%)")
        L.append("")
        L.append("Trades executed:")
        trs = ctx.get("trades", []) or []
        if not trs:
            L.append("  (none)")
        for t in trs:
            extra = f" | P&L {_inr(t.get('pnl'))}" if "pnl" in t else ""
            L.append(f"  • {t.get('side')} {t.get('qty')} {t.get('ticker')} @ "
                     f"{_inr(t.get('price'))} — {t.get('reason', '')}{extra}")
        L.append("")
        L.append("Top signals not taken:")
        sk = ctx.get("skipped", []) or []
        if not sk:
            L.append("  (none)")
        for s in sk[:3]:
            L.append(f"  • {s.get('ticker')} (score {s.get('score', 0):+.0f}): "
                     f"{s.get('why', '')}")

        L.extend(_health_section(ctx.get("health")))

        L.append("")
        llm = ctx.get("llm", {}) or {}
        provider = llm.get("provider", "none")
        L.append(f"LLM usage: {llm.get('calls', 0)}/{llm.get('max_calls', 0)} calls, "
                 f"~{llm.get('total_tokens', 0)} tokens (provider: {provider})")
        fb = llm.get("fallbacks") or []
        if fb:
            L.append("LLM fallbacks/failures: " + "; ".join(fb[:4]))
        if provider in ("none", "rule", "deterministic"):
            L.append("ℹ️ Running fully deterministic (no LLM) — "
                     "scores unaffected.")
        notes = ctx.get("notes", []) or []
        for n in notes:
            L.append(f"⚠️ {n}")
        L.append("")
        L.append("_Paper trading for research — not financial advice._")
        text = "\n".join(L)
        return text[:3900]  # hard cap under Telegram's 4096 limit
    except Exception:
        return "Bharat Trader report failed to build."
