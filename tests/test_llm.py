"""GroqLLM 的模型輪替：不連網，以假 client 模擬 Groq 的錯誤。"""
from __future__ import annotations

from types import SimpleNamespace

import groq
import httpx
import pytest

from assistant.errors import Unavailable
from assistant.llm import GroqLLM


def _err(cls, status):
    resp = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/x"))
    return cls("err", response=resp, body=None)


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = outcomes  # model -> Exception 或回應文字
        self.models: list[str] = []

    def create(self, **kwargs):
        model = kwargs["model"]
        self.models.append(model)
        out = self.outcomes[model]
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


def make_llm(outcomes, models="a,b,c"):
    llm = GroqLLM("dummy", models)
    fake = FakeCompletions(outcomes)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return llm, fake


def test_parses_comma_separated_models():
    llm, _ = make_llm({}, " a , b ,, c ")
    assert llm._models == ["a", "b", "c"]


def test_falls_back_when_rate_limited():
    llm, fake = make_llm({"a": _err(groq.RateLimitError, 429), "b": "你好", "c": "x"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "你好"
    assert fake.models == ["a", "b"]


def test_falls_back_when_model_removed():
    llm, fake = make_llm({"a": _err(groq.NotFoundError, 404), "b": '{"ok": 1}', "c": "x"})
    assert llm.chat_json([{"role": "user", "content": "hi"}]) == {"ok": 1}


def test_all_rate_limited_message():
    llm, fake = make_llm({m: _err(groq.RateLimitError, 429) for m in "abc"})
    with pytest.raises(Unavailable, match="額度"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert fake.models == ["a", "b", "c"]


def test_bad_key_stops_immediately():
    llm, fake = make_llm({"a": _err(groq.AuthenticationError, 401), "b": "x", "c": "x"})
    with pytest.raises(Unavailable, match="金鑰"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert fake.models == ["a"]


def test_think_tags_are_removed():
    llm, _ = make_llm({"a": "<think>先想一下\n</think>\n您好！", "b": "x", "c": "x"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "您好！"


def test_array_json_is_wrapped_for_retry():
    llm, _ = make_llm({"a": '[{"intent": "chat"}]', "b": "x", "c": "x"})
    assert llm.chat_json([{"role": "user", "content": "hi"}]) == {"_invalid_output": [{"intent": "chat"}]}
