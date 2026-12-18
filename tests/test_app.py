"""Assistant.respond 的整合測試：路由分派、發票流程與錯誤轉譯（不需 Gradio、不連網）。"""
from __future__ import annotations

from datetime import date

import pytest

from assistant import app as app_module
from assistant import config
from assistant.config import Settings
from assistant.errors import Unavailable
from assistant.knowledge import Chunk
from tests.conftest import FakeLLM
from tests.test_einvoice import make_left, make_right


class FakeKB:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=4):
        return self.chunks[:k]


@pytest.fixture
def make_assistant(tmp_path):
    settings = Settings(
        groq_api_key="dummy",
        chat_model="fake",
        embedding_model="fake",
        data_dir=tmp_path,
        lectures_dir=tmp_path / "lectures",
    )

    def _make(responses, kb=None):
        llm = FakeLLM(responses)
        return app_module.Assistant(settings, llm=llm, kb=kb), llm

    return _make


def test_expense_add_then_query(make_assistant):
    a, llm = make_assistant([
        {"intent": "expense_add", "fields": {"item": "拉麵", "amount": 180, "spent_at": "2026-12-17"}},
        {"categories": ["餐飲"]},
        "好的，已為您記下 2026-12-17 拉麵 NT$180（餐飲）。",
        {"intent": "expense_query", "fields": {"start": "2026-12-01", "end": "2026-12-31", "category": None}},
    ])
    reply = a.respond("昨天午餐拉麵 180", None, [])
    assert "拉麵" in reply and "180" in reply

    summary = a.respond("這個月花多少", None, [])
    assert "共 1 筆" in summary and "NT$180" in summary and "餐飲" in summary
    assert not llm.responses


def test_todo_add_and_query(make_assistant):
    a, _ = make_assistant([
        {"intent": "todo_add", "fields": {"title": "交報告", "due_at": "2026-12-25T15:00"}},
        "已為您新增待辦「交報告」，截止時間 2026-12-25 15:00。",
        {"intent": "todo_query", "fields": {"start": "2026-12-21", "end": "2026-12-27"}},
    ])
    assert "交報告" in a.respond("下週五下午三點交報告", None, [])
    listing = a.respond("下週有什麼待辦", None, [])
    assert "交報告" in listing and "2026-12-25 15:00" in listing


def test_qa_appends_citations(make_assistant):
    kb = FakeKB([Chunk("RAG 先檢索再生成。", "02_rag.md", "RAG › 概念", 0.9)])
    a, llm = make_assistant([
        {"intent": "qa", "fields": {"query": "RAG 是什麼"}},
        "RAG 是先從講義檢索相關段落，再交給模型生成答案。",
    ], kb=kb)
    reply = a.respond("RAG 是什麼？", None, [])
    assert reply.startswith("RAG 是先從講義檢索")
    assert "📚 出處：02_rag.md › RAG › 概念" in reply
    assert llm.calls[-1]["messages"][0]["content"] == app_module.persona.SYSTEM_PROMPT


def test_invoice_image_records_each_item(make_assistant, monkeypatch):
    left = make_left([("咖啡", 1, 55), ("麵包", 2, 35)], total=125, total_items=3, roc="1151218")
    right = make_right([("牛奶", 1, 0)])
    monkeypatch.setattr(app_module.einvoice, "decode_qr_image", lambda image: [right, left])
    a, llm = make_assistant([
        {"categories": ["餐飲", "餐飲"]},
        "已為您記錄發票消費：咖啡 NT$55、麵包 NT$70。",
    ])
    reply = a.respond("", object(), [])
    assert "咖啡" in reply and "麵包" in reply and "70" in reply
    assert llm.calls[0]["kind"] == "chat_json"  # 不經過 router，直接分類

    a2, _ = make_assistant([{"intent": "expense_query", "fields": {"start": "2026-12-18", "end": "2026-12-18"}}])
    assert "共 2 筆，合計 NT$125" in a2.respond("今天花多少", None, [])


def test_blank_text_without_image(make_assistant):
    a, llm = make_assistant([])
    assert "請輸入" in a.respond("   ", None, [])
    assert llm.calls == []


def test_unavailable_becomes_friendly_message(make_assistant):
    a, _ = make_assistant([Unavailable("逾時")])
    assert a.respond("你好", None, []).startswith("抱歉，助理暫時無法連線")


def test_invalid_input_message_is_shown(make_assistant):
    a, _ = make_assistant([
        {"intent": "todo_add", "fields": {"title": "繳費", "due_at": "2026-02-30"}},
    ])
    reply = a.respond("2/30 繳費", None, [])
    assert "2026-02-30" in reply or "日期" in reply


def test_uses_taipei_today(make_assistant, monkeypatch):
    from datetime import datetime

    monkeypatch.setattr(config, "now", lambda: datetime(2026, 12, 18, 9, 0, tzinfo=config.TIMEZONE))
    a, llm = make_assistant([{"intent": "chat", "fields": {}}, "您好！"])
    assert a.respond("你好", None, []) == "您好！"
    assert date(2026, 12, 18).isoformat() in llm.calls[0]["messages"][0]["content"]


def test_multiple_expenses_in_one_message(make_assistant):
    a, llm = make_assistant([
        {"intent": "expense_add", "fields": {"expenses": [
            {"item": "玉米蛋餅", "amount": 90, "spent_at": "2026-12-18"},
            {"item": "便當", "amount": 200, "spent_at": "2026-12-18"},
            {"item": "饅頭", "amount": 500, "spent_at": "2026-12-18"},
        ]}},
        {"categories": ["餐飲", "餐飲", "餐飲"]},
        "已為您記錄：玉米蛋餅 NT$90、便當 NT$200、饅頭 NT$500，合計 NT$790。",
    ])
    reply = a.respond("早上蛋餅 90，午餐便當 200，晚餐饅頭 500", None, [])
    assert all(s in reply for s in ("玉米蛋餅", "便當", "饅頭", "790"))
    assert [c["kind"] for c in llm.calls] == ["chat_json", "chat_json", "chat"]  # 分類只呼叫一次


def test_expense_add_with_router_categories_skips_classification(make_assistant):
    a, llm = make_assistant([
        {"intent": "expense_add", "fields": {"expenses": [
            {"item": "計程車", "amount": 280, "spent_at": "2026-12-17", "category": "交通"},
            {"item": "咖啡", "amount": 65, "spent_at": "2026-12-17", "category": "餐飲"},
        ]}},
        "已為您記錄：計程車 NT$280（交通）、咖啡 NT$65（餐飲）。",
    ])
    reply = a.respond("昨天計程車 280，咖啡 65", None, [])
    assert "計程車" in reply and "咖啡" in reply
    assert [c["kind"] for c in llm.calls] == ["chat_json", "chat"]  # 路由 + 潤飾，共 2 次
