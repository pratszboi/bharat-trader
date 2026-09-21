"""Tests for LLMClient.probe_groq — Groq connectivity check."""
import sys
import types

import pytest

from src.llm.client import LLMClient, LLMBudget


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _install_groq_stub(monkeypatch, reply=None, exc=None):
    """Install a fake `groq` module: reply text or raise exc on create()."""
    mod = types.ModuleType("groq")

    class _Msg:
        def __init__(self, content):
            self.content = content

    class _Choice:
        def __init__(self, content):
            self.message = _Msg(content)

    class _Resp:
        def __init__(self, content):
            self.choices = [_Choice(content)]

    class _Completions:
        @staticmethod
        def create(**kwargs):
            if exc is not None:
                raise exc
            return _Resp(reply)

    class _Chat:
        completions = _Completions()

    class Groq:
        def __init__(self, api_key=None):
            self.api_key = api_key
            self.chat = _Chat()

    mod.Groq = Groq
    monkeypatch.setitem(sys.modules, "groq", mod)
    return mod


def test_probe_no_key_returns_false_and_logs(monkeypatch):
    llm = LLMClient(LLMBudget(15))
    assert llm.probe_groq() is False
    assert llm.budget.calls == 0  # no key → no call spent
    assert any(a["provider"] == "groq" and not a["ok"]
               for a in llm.attempts)


def test_probe_success_consumes_one_budgeted_call(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _install_groq_stub(monkeypatch, reply="OK")
    llm = LLMClient(LLMBudget(15), groq_model="openai/gpt-oss-20b")
    assert llm.probe_groq() is True
    assert llm.budget.calls == 1
    assert any(a["provider"] == "groq" and a["ok"]
               and a["reason"].startswith("probe:")
               for a in llm.attempts)


def test_probe_api_error_returns_false_and_logs(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _install_groq_stub(monkeypatch, exc=RuntimeError("model_not_found"))
    llm = LLMClient(LLMBudget(15))
    assert llm.probe_groq() is False
    assert llm.budget.calls == 0  # failed call is not billed to budget
    reasons = [a["reason"] for a in llm.attempts if a["provider"] == "groq"]
    assert any("RuntimeError" in r for r in reasons)


def test_probe_respects_exhausted_budget(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _install_groq_stub(monkeypatch, reply="OK")
    llm = LLMClient(LLMBudget(0))
    assert llm.probe_groq() is False
    assert llm.budget.calls == 0
