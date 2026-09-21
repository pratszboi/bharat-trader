"""Telegram notifications via Bot API sendMessage.

Returns True on success, False on any failure — never raises, so the
engine can attempt it without risking the run.
"""
from __future__ import annotations

import os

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
                # retry once as plain text (no markdown to break)
                r = requests.post(
                    _API.format(token=token), timeout=20,
                    json={"chat_id": chat_id, "text": part})
                r.raise_for_status()
        return True
    except Exception:
        return False


def configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and
                os.environ.get("TELEGRAM_CHAT_ID"))
