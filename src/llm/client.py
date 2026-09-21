"""LLM client with a hard per-run call budget and provider failover.

Chain: Groq (openai/gpt-oss-20b) → Gemini (gemini-2.5-flash-lite) →
deterministic-only (complete_json returns None).

- complete_json() returns a dict on success, None on ANY failure.
- LLMBudget enforces max_calls_per_run; once exhausted, available()
  returns False and no further network calls are made.
- Tokens are estimated (chars/4) and logged per run into state.
- All third-party imports are lazy so missing packages never crash imports.
"""
from __future__ import annotations

import json
import os
import re


class LLMBudget:
    def __init__(self, max_calls: int = 15):
        self.max_calls = max(0, int(max_calls))
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def allow(self) -> bool:
        return self.calls < self.max_calls

    def record(self, prompt: str, completion: str) -> None:
        self.calls += 1
        try:
            self.prompt_tokens += max(1, len(prompt or "") // 4)
            self.completion_tokens += max(1, len(completion or "") // 4)
        except Exception:
            pass

    def summary(self) -> dict:
        return {"calls": self.calls, "max_calls": self.max_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens}


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


class LLMClient:
    def __init__(self, budget: LLMBudget | None = None,
                 groq_model: str = "openai/gpt-oss-20b",
                 gemini_model: str = "gemini-2.5-flash-lite",
                 temperature: float = 0.0):
        self.budget = budget or LLMBudget()
        self.groq_model = groq_model
        self.gemini_model = gemini_model
        self.temperature = temperature
        self.provider_used: str | None = None
        self.attempts: list[dict] = []  # {"provider","ok","reason"} per try

    def _log_attempt(self, provider: str, ok: bool, reason: str = "") -> None:
        try:
            self.attempts.append({"provider": provider, "ok": bool(ok),
                                  "reason": str(reason)[:120]})
        except Exception:
            pass

    def available(self) -> bool:
        if not self.budget.allow():
            return False
        return bool(os.environ.get("GROQ_API_KEY") or
                    os.environ.get("GEMINI_API_KEY"))

    def _try_groq(self, prompt: str) -> str | None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            self._log_attempt("groq", False, "no API key set")
            return None
        try:
            from groq import Groq
            client = Groq(api_key=key)
            resp = client.chat.completions.create(
                model=self.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            self._log_attempt("groq", True)
            return resp.choices[0].message.content or ""
        except Exception as e:
            self._log_attempt("groq", False, f"{type(e).__name__}")
            return None

    def _try_gemini(self, prompt: str) -> str | None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            self._log_attempt("gemini", False, "no API key set")
            return None
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            model = genai.GenerativeModel(
                self.gemini_model,
                generation_config={"temperature": self.temperature,
                                   "max_output_tokens": 300,
                                   "response_mime_type": "application/json"})
            resp = model.generate_content(prompt)
            self._log_attempt("gemini", True)
            return (getattr(resp, "text", "") or "").strip()
        except Exception as e:
            self._log_attempt("gemini", False, f"{type(e).__name__}")
            return None

    def probe_groq(self) -> bool:
        """One tiny Groq-only connectivity check ("Reply OK").

        Counts against the run budget so the 15-call cap stays hard.
        Attempt is logged with a "probe: " reason prefix. Never raises.
        """
        try:
            if not self.budget.allow():
                self._log_attempt("groq", False, "probe: budget exhausted")
                return False
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                self._log_attempt("groq", False, "probe: no API key set")
                return False
            from groq import Groq
            client = Groq(api_key=key)
            resp = client.chat.completions.create(
                model=self.groq_model,
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                temperature=0.0,
                max_tokens=5,
            )
            text = (resp.choices[0].message.content or "").strip()
            ok = "OK" in text.upper()
            self._log_attempt(
                "groq", ok,
                "probe: ok" if ok else f"probe: unexpected reply {text[:40]!r}")
            self.budget.record("groq connectivity probe", text)
            return ok
        except Exception as e:
            self._log_attempt("groq", False, f"probe: {type(e).__name__}")
            return False

    def complete_json(self, prompt: str) -> dict | None:
        """JSON-mode completion. Returns dict or None. Never raises."""
        try:
            if not self.budget.allow():
                return None
            text, provider = None, None
            if os.environ.get("GROQ_API_KEY"):
                text = self._try_groq(prompt)
                provider = "groq"
            if text is None and os.environ.get("GEMINI_API_KEY"):
                text = self._try_gemini(prompt)
                provider = "gemini"
            if text is None:
                return None
            data = _extract_json(text)
            if data is None:
                return None
            self.budget.record(prompt, text)
            self.provider_used = provider
            return data
        except Exception:
            return None
