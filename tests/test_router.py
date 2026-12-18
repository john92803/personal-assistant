from datetime import date

import pytest
from pydantic import BaseModel

from assistant import router
from assistant.errors import Unavailable
from assistant.router import (ChatFields, ExpenseAddFields, ExpenseQueryFields, QAFields,
                              TodoAddFields, TodoQueryFields, route)
from tests.conftest import FakeLLM

TODAY = date(2026, 12, 18)  # 星期五


@pytest.mark.parametrize("data,cls", [
    ({"intent": "qa", "fields": {"query": "RAG 是什麼"}}, QAFields),
    ({"intent": "todo_add", "fields": {"title": "交報告", "due_at": "2026-12-25T15:00"}}, TodoAddFields),
    ({"intent": "todo_query", "fields": {"start": "2026-12-14", "end": "2026-12-20"}}, TodoQueryFields),
    ({"intent": "expense_add", "fields": {"item": "午餐", "amount": 120, "spent_at": "2026-12-17"}}, ExpenseAddFields),
    ({"intent": "expense_query", "fields": {"category": "餐飲"}}, ExpenseQueryFields),
    ({"intent": "chat", "fields": {}}, ChatFields),
])
def test_valid_parse_per_intent(data, cls):
    llm = FakeLLM([data])
    res = route(llm, "x", [], TODAY)
    assert res.intent == data["intent"]
    assert isinstance(res.fields, cls)
    assert len(llm.calls) == 1


def test_chat_without_fields_ok():
    res = route(FakeLLM([{"intent": "chat"}]), "你好", [], TODAY)
    assert res.intent == "chat"


def test_date_fields_parsed_to_date():
    llm = FakeLLM([{"intent": "todo_query", "fields": {"start": "2026-12-14", "end": "2026-12-20"}}])
    res = route(llm, "這週待辦", [], TODAY)
    assert res.fields.start == date(2026, 12, 14)
    assert res.fields.end == date(2026, 12, 20)
    llm = FakeLLM([{"intent": "expense_query", "fields": {"start": "2026-12-01", "end": "2026-12-31"}}])
    res = route(llm, "這個月", [], TODAY)
    assert res.fields.start == date(2026, 12, 1) and isinstance(res.fields.end, date)


def test_retry_once_then_success():
    llm = FakeLLM([{"intent": "bogus", "fields": {}},
                   {"intent": "qa", "fields": {"query": "Token 是什麼"}}])
    res = route(llm, "Token?", [], TODAY)
    assert res.intent == "qa"
    assert len(llm.calls) == 2
    second = llm.calls[1]["messages"]
    assert "驗證失敗" in second[-1]["content"]
    assert "bogus" in second[-1]["content"]
    assert len(second) == len(llm.calls[0]["messages"]) + 2


def test_invalid_twice_falls_back_to_chat():
    llm = FakeLLM([{"intent": "bogus"}, {"intent": "expense_add", "fields": {"item": "x"}}])
    res = route(llm, "亂七八糟", [], TODAY)
    assert res.intent == "chat"
    assert isinstance(res.fields, ChatFields)
    assert len(llm.calls) == 2


def test_negative_amount_is_invalid():
    llm = FakeLLM([{"intent": "expense_add", "fields": {"item": "a", "amount": -5, "spent_at": "2026-12-18"}}] * 2)
    assert route(llm, "x", [], TODAY).intent == "chat"


def test_unknown_category_becomes_none():
    llm = FakeLLM([{"intent": "expense_query", "fields": {"category": "太空旅行", "keyword": " 咖啡 "}}])
    res = route(llm, "x", [], TODAY)
    assert res.fields.category is None
    assert res.fields.keyword == "咖啡"


def test_unavailable_propagates():
    with pytest.raises(Unavailable):
        route(FakeLLM([Unavailable("down")]), "x", [], TODAY)
    with pytest.raises(Unavailable):
        route(FakeLLM([{"intent": "bogus"}, Unavailable("down")]), "x", [], TODAY)


def test_history_trimmed_to_last_six():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10)]
    llm = FakeLLM([{"intent": "chat", "fields": {}}])
    route(llm, "now", history, TODAY)
    msgs = llm.calls[0]["messages"]
    assert msgs[0]["role"] == "system"
    assert [m["content"] for m in msgs[1:-1]] == [f"m{i}" for i in range(4, 10)]
    assert msgs[-1] == {"role": "user", "content": "now"}


def test_history_extra_keys_stripped():
    llm = FakeLLM([{"intent": "chat", "fields": {}}])
    route(llm, "x", [{"role": "user", "content": "a", "metadata": {}}], TODAY)
    assert llm.calls[0]["messages"][1] == {"role": "user", "content": "a"}


def test_system_prompt_has_date_and_weekday():
    llm = FakeLLM([{"intent": "chat", "fields": {}}])
    route(llm, "x", [], TODAY)
    system = llm.calls[0]["messages"][0]["content"]
    assert "2026-12-18" in system
    assert "星期五" in system
    assert llm.calls[0]["kind"] == "chat_json"


def test_route_result_fields_is_basemodel():
    res = route(FakeLLM([{"intent": "qa", "fields": {"query": " hi "}}]), "x", [], TODAY)
    assert isinstance(res.fields, BaseModel) and res.fields.query == "hi"
    assert router.INTENTS[0] == "qa"


def test_expense_add_accepts_multiple_entries():
    """一句話多筆消費：fields.expenses 為陣列。"""
    llm = FakeLLM([{"intent": "expense_add", "fields": {"expenses": [
        {"item": "玉米蛋餅", "amount": 90, "spent_at": "2026-12-18"},
        {"item": "便當", "amount": 200, "spent_at": "2026-12-18"},
    ]}}])
    res = route(llm, "早餐蛋餅 90，午餐便當 200", [], TODAY)
    assert [(e.item, e.amount) for e in res.fields.expenses] == [("玉米蛋餅", 90), ("便當", 200)]


def test_expense_add_single_shape_still_accepted():
    llm = FakeLLM([{"intent": "expense_add", "fields": {"item": "午餐", "amount": 120, "spent_at": "2026-12-17"}}])
    res = route(llm, "x", [], TODAY)
    assert len(res.fields.expenses) == 1 and res.fields.expenses[0].item == "午餐"


def test_array_output_triggers_retry():
    """模型回傳陣列（被 llm 包成 _invalid_output）時重試，並在修正訊息中說明。"""
    llm = FakeLLM([
        {"_invalid_output": [{"intent": "expense_add"}]},
        {"intent": "expense_add", "fields": {"expenses": [{"item": "饅頭", "amount": 500, "spent_at": "2026-12-18"}]}},
    ])
    res = route(llm, "x", [], TODAY)
    assert res.intent == "expense_add" and len(llm.calls) == 2
    assert "單一 JSON 物件" in llm.calls[1]["messages"][-1]["content"]
