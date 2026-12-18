from datetime import date, datetime

import pytest

from assistant.errors import InvalidInput
from assistant.todo import add_todo, list_todos

NOW = datetime(2026, 12, 18, 9, 30)


def test_add_returns_todo_with_id(db_conn):
    t = add_todo(db_conn, "  交報告 ", "2026-12-25", NOW)
    assert (t.id, t.title, t.due_at, t.done) == (1, "交報告", "2026-12-25", False)
    row = db_conn.execute("SELECT * FROM todos").fetchone()
    assert row["created_at"] == "2026-12-18T09:30"


def test_add_without_due(db_conn):
    assert add_todo(db_conn, "買菜", None, NOW).due_at is None


def test_add_with_time(db_conn):
    assert add_todo(db_conn, "開會", "2026-12-25T15:00", NOW).due_at == "2026-12-25T15:00"


@pytest.mark.parametrize("bad", ["2026/12/25", "12-25", "2026-12-25 15:00", "明天", "2026-12-25T1500", "", "2026-12-25T15:00:00"])
def test_add_bad_format(db_conn, bad):
    with pytest.raises(InvalidInput):
        add_todo(db_conn, "x", bad, NOW)


@pytest.mark.parametrize("bad", ["2026-02-30", "2026-13-01", "2026-12-25T25:00", "2026-12-25T12:60"])
def test_add_impossible_dates(db_conn, bad):
    with pytest.raises(InvalidInput):
        add_todo(db_conn, "x", bad, NOW)


@pytest.mark.parametrize("title", ["", "   ", "\n"])
def test_add_empty_title(db_conn, title):
    with pytest.raises(InvalidInput):
        add_todo(db_conn, title, None, NOW)
    assert db_conn.execute("SELECT COUNT(*) FROM todos").fetchone()[0] == 0


def test_list_ordering_null_last(db_conn):
    add_todo(db_conn, "無期限", None, NOW)
    add_todo(db_conn, "晚", "2026-12-30", NOW)
    add_todo(db_conn, "早", "2026-12-20", NOW)
    add_todo(db_conn, "同日有時間", "2026-12-20T08:00", NOW)
    titles = [t.title for t in list_todos(db_conn)]
    assert titles == ["早", "同日有時間", "晚", "無期限"]


def test_range_inclusive_with_datetimes_on_end_date(db_conn):
    add_todo(db_conn, "前一天", "2026-12-13", NOW)
    add_todo(db_conn, "起日", "2026-12-14", NOW)
    add_todo(db_conn, "迄日晚上", "2026-12-20T23:59", NOW)
    add_todo(db_conn, "迄日", "2026-12-20", NOW)
    add_todo(db_conn, "隔天", "2026-12-21", NOW)
    add_todo(db_conn, "隔天凌晨", "2026-12-21T00:00", NOW)
    add_todo(db_conn, "無期限", None, NOW)
    got = [t.title for t in list_todos(db_conn, date(2026, 12, 14), date(2026, 12, 20))]
    assert got == ["起日", "迄日", "迄日晚上"]


def test_open_ended_ranges(db_conn):
    add_todo(db_conn, "a", "2026-12-10", NOW)
    add_todo(db_conn, "b", "2026-12-20", NOW)
    add_todo(db_conn, "n", None, NOW)
    assert [t.title for t in list_todos(db_conn, start=date(2026, 12, 15))] == ["b"]
    assert [t.title for t in list_todos(db_conn, end=date(2026, 12, 15))] == ["a"]


def test_include_done(db_conn):
    a = add_todo(db_conn, "done", "2026-12-20", NOW)
    add_todo(db_conn, "open", "2026-12-21", NOW)
    db_conn.execute("UPDATE todos SET done = 1 WHERE id = ?", (a.id,))
    db_conn.commit()
    assert [t.title for t in list_todos(db_conn)] == ["open"]
    all_ = list_todos(db_conn, include_done=True)
    assert [(t.title, t.done) for t in all_] == [("done", True), ("open", False)]
