from types import SimpleNamespace as NS

from assistant import persona
from assistant.errors import Unavailable
from assistant.persona import (chat, format_expense_summary, format_expenses_added, format_todo_added,
                               format_todo_list, polish)
from tests.conftest import FakeLLM


def test_format_todo_added():
    assert "「交報告」" in format_todo_added(NS(title="交報告", due_at="2026-12-25T15:00"))
    assert "2026-12-25 15:00" in format_todo_added(NS(title="交報告", due_at="2026-12-25T15:00"))
    assert "未設定截止日" in format_todo_added(NS(title="買菜", due_at=None))


def test_format_todo_list():
    todos = [NS(title="A", due_at="2026-12-20T09:00"), NS(title="B", due_at=None)]
    out = format_todo_list(todos, "2026-12-14", "2026-12-20")
    assert "2026-12-14 至 2026-12-20" in out and "共有 2 項" in out
    assert "• A（截止：2026-12-20 09:00）" in out and "• B（截止：未設定）" in out


def test_format_todo_list_empty():
    assert format_todo_list([], None, None) == "目前沒有待辦事項。"
    assert "2026-12-01 起" in format_todo_list([], "2026-12-01", None)
    assert "沒有待辦" in format_todo_list([], None, "2026-12-31")


def _e(item, amount, spent_at="2026-12-18", cat="餐飲"):
    return NS(item=item, amount=amount, spent_at=spent_at, category=cat)


def test_format_expenses_added_money_and_total():
    one = format_expenses_added([_e("午餐", 1240, "2026-12-18T12:00")])
    assert "NT$1,240" in one and "2026-12-18 12:00" in one and "合計" not in one
    two = format_expenses_added([_e("a", 1000), _e("b", 240)])
    assert "合計 NT$1,240" in two


def test_format_expense_summary_basic():
    s = NS(expenses=[_e("午餐", 100)], count=1, total=100, by_category={"餐飲": 100}, start=None, end=None)
    out = format_expense_summary(s)
    assert "共 1 筆，合計 NT$100" in out and "• 餐飲：NT$100" in out
    assert "明細：" in out and "僅顯示" not in out and "查詢範圍" not in out


def test_format_expense_summary_truncated_note_and_order():
    s = NS(expenses=[_e("a", 1), _e("b", 2)], count=5, total=12345, by_category={"交通": 5, "餐飲": 12340},
           start="2026-12-01", end="2026-12-31")
    out = format_expense_summary(s)
    assert "僅顯示最新 2 筆" in out
    assert "查詢範圍：2026-12-01 至 2026-12-31" in out
    assert "NT$12,345" in out
    assert out.index("餐飲：") < out.index("交通：")  # 金額大者在前


def test_format_expense_summary_empty():
    s = NS(expenses=[], count=0, total=0, by_category={}, start=None, end=None)
    assert format_expense_summary(s) == "這段期間沒有消費紀錄。"
    s.start, s.end = "2026-12-01", "2026-12-31"
    assert "2026-12-01 至 2026-12-31 期間沒有消費紀錄" in format_expense_summary(s)


def test_polish_keeps_reply_when_facts_present_comma_normalized():
    llm = FakeLLM(["好的，已記錄 午餐 共 NT$1240。"])
    out = polish(llm, "午餐1240", "草稿", ["NT$1,240", "午餐"])
    assert out == "好的，已記錄 午餐 共 NT$1240。"
    assert llm.calls[0]["messages"][0]["content"] == persona.SYSTEM_PROMPT
    assert "草稿" in llm.calls[0]["messages"][1]["content"]


def test_polish_falls_back_when_fact_missing():
    assert polish(FakeLLM(["已記錄午餐。"]), "u", "DRAFT", ["午餐", "NT$100"]) == "DRAFT"


def test_polish_falls_back_when_empty():
    assert polish(FakeLLM(["   "]), "u", "DRAFT", []) == "DRAFT"
    assert polish(FakeLLM([None]), "u", "DRAFT", []) == "DRAFT"


def test_polish_falls_back_on_unavailable():
    assert polish(FakeLLM([Unavailable("x")]), "u", "DRAFT", ["a"]) == "DRAFT"


def test_polish_no_facts_returns_reply_stripped():
    assert polish(FakeLLM([" 好 "]), "u", "DRAFT", []) == "好"


def test_chat_message_assembly():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}", "x": 1} for i in range(9)]
    llm = FakeLLM(["哈囉"])
    assert chat(llm, "你好", history) == "哈囉"
    msgs = llm.calls[0]["messages"]
    assert msgs[0] == {"role": "system", "content": persona.SYSTEM_PROMPT}
    assert [m["content"] for m in msgs[1:-1]] == [f"m{i}" for i in range(3, 9)]
    assert all(set(m) == {"role", "content"} for m in msgs)
    assert msgs[-1] == {"role": "user", "content": "你好"}


def test_chat_unavailable_propagates():
    import pytest
    with pytest.raises(Unavailable):
        chat(FakeLLM([Unavailable("x")]), "hi", [])
