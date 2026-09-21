"""JSON state store: data/state.json.

Holds cash, positions, trade log, event-study DB, LLM usage, run history.
Writes are atomic (tmp file + rename). load() creates the file with the
configured starting capital on first run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

STATE_REL = Path("data") / "state.json"
MAX_TRADES = 500
MAX_RUNS = 250
MAX_EVENTS = 2000


def repo_root() -> Path:
    """Walk up from this file until config/settings.yaml is found."""
    p = Path(__file__).resolve()
    for parent in [p, *p.parents]:
        if (parent / "config" / "settings.yaml").exists():
            return parent
    return p.parents[2]  # src/store -> repo


def state_path() -> Path:
    return repo_root() / STATE_REL


def default_state(capital: float = 100000.0) -> dict:
    return {
        "cash": float(capital),
        "positions": {},
        "trades": [],
        "events": [],
        "llm_usage": {"calls": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "runs": 0},
        "run_history": [],
        "locked_date": None,
    }


def load(capital: float = 100000.0) -> dict:
    path = state_path()
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            base = default_state(capital)
            base.update(data if isinstance(data, dict) else {})
            return base
        except Exception:
            pass
    return default_state(capital)


def save(state: dict) -> bool:
    """Atomic write. Returns True on success, False otherwise (never raises)."""
    try:
        path = state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # trim unbounded lists
        if isinstance(state.get("trades"), list):
            state["trades"] = state["trades"][-MAX_TRADES:]
        if isinstance(state.get("run_history"), list):
            state["run_history"] = state["run_history"][-MAX_RUNS:]
        if isinstance(state.get("events"), list):
            state["events"] = state["events"][-MAX_EVENTS:]
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except Exception:
        return False
