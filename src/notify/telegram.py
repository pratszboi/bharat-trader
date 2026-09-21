"""Telegram notifications via Bot API sendMessage.

Returns True on success, False on any failure — never raises, so the
engine can attempt it without risking the run. On failure the HTTP status
and first 200 chars of the response body go to stderr (v2: so the GitHub
Actions log shows WHY a send failed instead of just False).
"""
from __future__ import annotations

import os
import sys

import requests

_API = "https://api.telegram.org/bot{token}/sendMessage"
_MAX = 4000  # keep under Telegram's 4096-char limit


def _chunks(text: str):
    for i in range(0, len(text), _MAX):
        yield text[i:i + _MAX]


def send(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return False
    try:
        for part in _chunks(text or ""):
            r = requests.post(
                _API.format(token=token), timeout=20,
                json={"chat_id": chat_id, "text": part,
                      "disable_web_page_preview": True})
            if r.status_code != 200:
                print(f"[telegram] send failed: HTTP {r.status_code} — "
                      f"{(r.text or '')[:200]}", file=sys.stderr, flush=True)
                # retry once as plain text (no markdown to break)
                r = requests.post(
                    _API.format(token=token), timeout=20,
                    json={"chat_id": chat_id, "text": part})
                r.raise_for_status()
        return True
    except Exception as e:
        print(f"[telegram] send exception: {type(e).__name__}: "
              f"{str(e)[:200]}", file=sys.stderr, flush=True)
        return False


def configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and
                os.environ.get("TELEGRAM_CHAT_ID"))
