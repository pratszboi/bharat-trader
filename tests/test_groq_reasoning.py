"""Tests for reasoning-model-aware Groq requests (gpt-oss family)."""
import sys
import types

import pytest

from src.llm.client import LLMClient, LLMBudget


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


class _Capture:
    kwargs = None
    reply = "OK"
    exc = None


def _install_capturing_stub(monkeypatch, reply="OK", exc=None):
    cap = _Capture()
    cap.reply = reply
    cap.exc = exc
    cap.kwargs = None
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
            cap.kwargs = kwargs
            if cap.exc is not None:
                raise cap.exc
            return _Resp(cap.reply)

    class _Chat:
        completions = _Completions()

    class Groq:
        def __init__(self, api_key=None):
            self.chat = _Chat()

    mod.Groq = Groq
    monkeypatch.setitem(sys.modules, "groq", mod)
    return cap


def test_gpt_oss_gets_reasoning_params_and_no_response_format(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    cap = _install_capturing_stub(monkeypatch, reply='{"a": 1}')
    llm = LLMClient(LLMBudget(15), groq_model="openai/gpt-oss-20b")
    assert llm.complete_json("hi") == {"a": 1}
    assert cap.kwargs["model"] == "openai/gpt-oss-20b"
    assert cap.kwargs["reasoning_effort"] == "medium"  # full reasoning, not degraded
    assert cap.kwargs["include_reasoning"] is False
    assert cap.kwargs["max_tokens"] == 1500  # headroom for the trace
    assert "response_format" not in cap.kwargs  # flaky on gpt-oss; prompt-driven


def test_reasoning_effort_configurable(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    cap = _install_capturing_stub(monkeypatch, reply='{"a": 1}')
    llm = LLMClient(LLMBudget(15), groq_model="openai/gpt-oss-20b",
                    groq_reasoning_effort="high")
    llm.complete_json("hi")
    assert cap.kwargs["reasoning_effort"] == "high"


def test_non_reasoning_model_keeps_json_object_mode(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    cap = _install_capturing_stub(monkeypatch, reply='{"a": 1}')
    llm = LLMClient(LLMBudget(15), groq_model="llama-3.3-70b-versatile")
    assert llm.complete_json("hi") == {"a": 1}
    assert cap.kwargs["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in cap.kwargs
    assert "include_reasoning" not in cap.kwargs


def test_instruction_driven_json_parsed_from_prose(monkeypatch):
    # gpt-oss path: no response_format, model wraps JSON in prose/fences
    monkeypatch.setenv("GROQ_API_KEY", "k")
    _install_capturing_stub(
        monkeypatch,
        reply='Here you go:\n```json\n{"action": "HOLD", "confidence": 0.5}\n```')
    llm = LLMClient(LLMBudget(15), groq_model="openai/gpt-oss-20b")
    assert llm.complete_json("hi") == {"action": "HOLD", "confidence": 0.5}


def test_error_message_captured_not_just_type(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    _install_capturing_stub(monkeypatch, exc=RuntimeError("model decommissioned"))
    llm = LLMClient(LLMBudget(15))
    assert llm.complete_json("hi") is None
    reasons = [a["reason"] for a in llm.attempts if a["provider"] == "groq"]
    assert any("RuntimeError" in r and "decommissioned" in r for r in reasons)
