"""Email fallback via SMTP. Returns True/False, never raises."""
from __future__ import annotations

import os
import smtplib
from email.mime.text import MIMEText


def send(subject: str, body: str) -> bool:
    host = os.environ.get("SMTP_HOST", "")
    to = os.environ.get("SMTP_TO", "")
    if not host or not to:
        return False
    try:
        port = int(os.environ.get("SMTP_PORT", "587") or 587)
        user = os.environ.get("SMTP_USER", "")
        pwd = os.environ.get("SMTP_PASS", "")
        frm = os.environ.get("SMTP_FROM", "") or user
        msg = MIMEText(body or "", "plain", "utf-8")
        msg["Subject"] = subject
        msg["From"] = frm
        msg["To"] = to
        with smtplib.SMTP(host, port, timeout=20) as s:
            s.starttls()
            if user and pwd:
                s.login(user, pwd)
            s.sendmail(frm, [to], msg.as_string())
        return True
    except Exception:
        return False


def configured() -> bool:
    return bool(os.environ.get("SMTP_HOST") and os.environ.get("SMTP_TO"))
