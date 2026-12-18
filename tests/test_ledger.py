from datetime import date

import pytest

from assistant import ledger
from assistant.einvoice import split_left_right
from assistant.errors import InvalidInput, Unavailable
from assistant.ledger import add_expense, add_expenses, classify_items, query_expenses, record_from_invoice
from tests.conftest import FakeLLM
from tests.test_einvoice import make_left, make_right


def test_classify_empty_no_call():
    llm = FakeLLM()
    assert classify_items(llm, []) == []
    assert llm.calls == []


def test_classify_ok_single_call():
    llm = FakeLLM([{"categories": ["餐飲", "交通"]}])
    assert classify_items(llm, ["午餐", "捷運"]) == ["餐飲", "交通"]
    assert len(llm.calls) == 1
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "午餐" in prompt and "捷運" in prompt


@pytest.mark.parametrize("resp", [
    {"categories": ["餐飲"]},
    {"categories": "餐飲"},
    {},
    {"categories": None},
])
def test_classify_bad_shape_all_default(resp):
    assert classify_items(FakeLLM([resp]), ["a", "b"]) == ["其他", "其他"]


def test_classify_invalid_values_default():
    llm = FakeLLM([{"categories": ["餐飲", "太空", 3, None]}])
    assert classify_items(llm, list("abcd")) == ["餐飲", "其他", "其他", "其他"]


@pytest.mark.parametrize("args", [
    ("", 10, "2026-12-18"),
    ("  ", 10, "2026-12-18"),
    ("x", 0, "2026-12-18"),
    ("x", -1, "2026-12-18"),
    ("x", 1.5, "2026-12-18"),
    ("x", True, "2026-12-18"),
    ("x", 10, "2026/12/18"),
    ("x", 10, "2026-02-30"),
    ("x", 10, "2026-12-18T25:00"),
    ("x", 10, ""),
])
def test_add_expense_validation_before_llm(db_conn, args):
    llm = FakeLLM()
    with pytest.raises(InvalidInput):
        add_expense(db_conn, llm, *args)
    assert llm.calls == []
    assert db_conn.execute("SELECT COUNT(*) FROM expenses").fetchone()[0] == 0


def test_add_expense_ok(db_conn):
    llm = FakeLLM([{"categories": ["餐飲"]}])
    e = add_expense(db_conn, llm, " 午餐 ", 120, "2026-12-17")
    assert (e.id, e.item, e.amount, e.spent_at, e.category) == (1, "午餐", 120, "2026-12-17", "餐飲")
    assert db_conn.execute("SELECT category FROM expenses").fetchone()[0] == "餐飲"


def test_add_expenses_single_classification_call(db_conn):
    llm = FakeLLM([{"categories": ["餐飲", "交通", "其他"]}])
    res = add_expenses(db_conn, llm, [("a", 1, "2026-12-01"), ("b", 2, "2026-12-02T10:00"), ("c", 3, "2026-12-03")])
    assert len(llm.calls) == 1
    assert [e.category for e in res] == ["餐飲", "交通", "其他"]
    assert [e.id for e in res] == [1, 2, 3]


def test_add_expenses_one_invalid_writes_nothing(db_conn):
    llm = FakeLLM()
    with pytest.raises(InvalidInput):
        add_expenses(db_conn, llm, [("a", 1, "2026-12-01"), ("b", 0, "2026-12-02")])
    assert llm.calls == []
    assert db_conn.execute("SELECT COUNT(*) FROM expenses").fetchone()[0] == 0


def test_add_expense_unavailable_propagates(db_conn):
    with pytest.raises(Unavailable):
        add_expense(db_conn, FakeLLM([Unavailable("x")]), "a", 1, "2026-12-01")


@pytest.fixture
def seeded(db_conn):
    llm = FakeLLM([{"categories": ["餐飲", "餐飲", "交通", "購物", "餐飲"]}])
    add_expenses(db_conn, llm, [
        ("早餐", 50, "2026-12-01T08:00"),
        ("午餐", 100, "2026-12-10"),
        ("捷運", 30, "2026-12-10T09:00"),
        ("折扣 50%", 200, "2026-12-15T12:00"),
        ("晚餐", 150, "2026-12-20T19:30"),
    ])
    return db_conn


def test_query_all_newest_first(seeded):
    s = query_expenses(seeded)
    assert [e.item for e in s.expenses] == ["晚餐", "折扣 50%", "捷運", "午餐", "早餐"]
    assert s.count == 5 and s.total == 530
    assert s.by_category == {"餐飲": 300, "交通": 30, "購物": 200}


def test_query_range_includes_time_on_end_date(seeded):
    s = query_expenses(seeded, start=date(2026, 12, 10), end=date(2026, 12, 20))
    assert [e.item for e in s.expenses] == ["晚餐", "折扣 50%", "捷運", "午餐"]
    assert s.start == date(2026, 12, 10) and s.end == date(2026, 12, 20)
    s = query_expenses(seeded, start=date(2026, 12, 1), end=date(2026, 12, 1))
    assert [e.item for e in s.expenses] == ["早餐"]


def test_query_category_and_keyword(seeded):
    s = query_expenses(seeded, category="餐飲")
    assert s.count == 3 and s.total == 300
    s = query_expenses(seeded, keyword="餐")
    assert s.count == 3
    s = query_expenses(seeded, category="交通", keyword="餐")
    assert s.count == 0 and s.total == 0 and s.by_category == {}


def test_query_keyword_literal_percent_and_underscore(seeded):
    assert [e.item for e in query_expenses(seeded, keyword="%").expenses] == ["折扣 50%"]
    assert query_expenses(seeded, keyword="_").count == 0
    assert query_expenses(seeded, keyword="50%").count == 1


def test_query_limit_vs_totals(seeded):
    s = query_expenses(seeded, limit=2)
    assert len(s.expenses) == 2
    assert [e.item for e in s.expenses] == ["晚餐", "折扣 50%"]
    assert s.count == 5 and s.total == 530
    assert sum(s.by_category.values()) == 530


def test_query_empty(db_conn):
    s = query_expenses(db_conn)
    assert (s.expenses, s.count, s.total, s.by_category) == ([], 0, 0, {})


def test_query_same_time_ordered_by_id_desc(db_conn):
    llm = FakeLLM([{"categories": ["其他", "其他"]}])
    add_expenses(db_conn, llm, [("a", 1, "2026-12-01"), ("b", 1, "2026-12-01")])
    assert [e.item for e in query_expenses(db_conn).expenses] == ["b", "a"]


def test_record_from_invoice_per_item(db_conn):
    left = make_left(items=[("牛奶", 2, 35), ("麵包", 1, 40.5)], total=111)
    llm = FakeLLM([{"categories": ["餐飲", "餐飲"]}])
    res = record_from_invoice(db_conn, llm, [left])
    assert [(e.item, e.amount, e.spent_at) for e in res] == [("牛奶", 70, "2026-12-18"), ("麵包", 40, "2026-12-18")]
    assert len(llm.calls) == 1
    assert db_conn.execute("SELECT COUNT(*) FROM expenses").fetchone()[0] == 2


def test_record_from_invoice_left_right_payloads(db_conn):
    left = make_left(items=[("A", 1, 10)], total=30, n_in_qr=1, total_items=2)
    right = make_right([("B", 1, 20)])
    llm = FakeLLM([{"categories": ["其他", "其他"]}])
    res = record_from_invoice(db_conn, llm, [right, left])
    assert [e.item for e in res] == ["A", "B"]


def test_record_from_invoice_no_items_fallback(db_conn):
    left = make_left(items=[], total=250, invoice_no="AB12345678")
    llm = FakeLLM([{"categories": ["其他"]}])
    res = record_from_invoice(db_conn, llm, [left])
    assert len(res) == 1
    assert res[0].item == "發票 AB12345678" and res[0].amount == 250 and res[0].spent_at == "2026-12-18"


def test_record_from_invoice_bad_payload(db_conn):
    with pytest.raises(InvalidInput):
        record_from_invoice(db_conn, FakeLLM(), ["garbage"])


def test_add_expenses_uses_given_categories_without_llm(db_conn):
    """路由時已分類：不再呼叫 LLM；不合法或缺少的才補分類。"""
    from assistant.ledger import add_expenses
    from tests.conftest import FakeLLM

    llm = FakeLLM()
    out = add_expenses(db_conn, llm, [("便當", 100, "2026-12-18"), ("捷運", 25, "2026-12-18")], ["餐飲", "交通"])
    assert [e.category for e in out] == ["餐飲", "交通"] and llm.calls == []

    llm = FakeLLM([{"categories": ["娛樂"]}])
    out = add_expenses(db_conn, llm, [("咖啡", 65, "2026-12-18"), ("電影", 300, "2026-12-18")], ["餐飲", "亂填"])
    assert [e.category for e in out] == ["餐飲", "娛樂"]
    assert "電影" in llm.calls[0]["messages"][0]["content"] and "咖啡" not in llm.calls[0]["messages"][0]["content"]
