"""Daily report builder — plain markdown, safe for Telegram & email."""
from __future__ import annotations


def _inr(x) -> str:
    try:
        return f"₹{float(x):,.0f}"
    except Exception:
        return "₹0"


def build(ctx: dict) -> str:
    """ctx keys: date, regime, portfolio_value, prev_value, day_pnl_pct,
    cash, positions(list of dicts), trades(list), skipped(list),
    llm(dict), notes(list), prices(dict). Never raises."""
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
        L.append("")
        llm = ctx.get("llm", {}) or {}
        L.append(f"LLM usage: {llm.get('calls', 0)}/{llm.get('max_calls', 0)} calls, "
                 f"~{llm.get('total_tokens', 0)} tokens "
                 f"({llm.get('provider', 'none')})")
        notes = ctx.get("notes", []) or []
        for n in notes:
            L.append(f"⚠️ {n}")
        L.append("")
        L.append("_Paper trading for research — not financial advice._")
        return "\n".join(L)
    except Exception:
        return "Bharat Trader report failed to build."
