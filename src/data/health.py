"""Data & API health tracker.

Every external source records success/failure here so the daily report can
show exactly what worked and what didn't. Cap stored failed items at 20 per
source to keep state.json small. Never raises.
"""
from __future__ import annotations

MAX_ITEMS = 20

# Sources the engine is expected to report on.
SOURCES = ("yfinance", "news", "llm_groq", "llm_gemini", "telegram", "email")


class HealthTracker:
    def __init__(self):
        self._d: dict[str, dict] = {
            s: {"ok": 0, "failed": 0, "items": []} for s in SOURCES
        }

    def record(self, source: str, ok: bool, item: str = "",
               reason: str = "") -> None:
        try:
            if source not in self._d:
                self._d[source] = {"ok": 0, "failed": 0, "items": []}
            slot = self._d[source]
            if ok:
                slot["ok"] += 1
            else:
                slot["failed"] += 1
                if item and len(slot["items"]) < MAX_ITEMS:
                    entry = str(item)
                    if reason:
                        entry += f" ({str(reason)[:80]})"
                    if entry not in slot["items"]:
                        slot["items"].append(entry)
        except Exception:
            pass

    def summary(self) -> dict:
        """{source: {ok, failed, items}} — JSON-serializable."""
        try:
            return {s: {"ok": int(v["ok"]), "failed": int(v["failed"]),
                        "items": list(v["items"][:MAX_ITEMS])}
                    for s, v in self._d.items()}
        except Exception:
            return {}

    def to_dict(self) -> dict:
        return self.summary()

    @classmethod
    def from_dict(cls, d: dict | None) -> "HealthTracker":
        h = cls()
        try:
            for s, v in (d or {}).items():
                if isinstance(v, dict):
                    h._d[str(s)] = {
                        "ok": int(v.get("ok", 0)),
                        "failed": int(v.get("failed", 0)),
                        "items": list(v.get("items", []))[:MAX_ITEMS],
                    }
        except Exception:
            pass
        return h
