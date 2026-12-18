"""待辦事項：新增、查詢（依截止日排序與範圍篩選）。"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from assistant.errors import InvalidInput

_DUE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(T\d{2}:\d{2})?")
_DUE_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M")


@dataclass
class Todo:
    id: int
    title: str
    due_at: str | None
    done: bool


def _validate_due(due_at: str) -> None:
    """確認截止日是 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM，且為真實存在的日期時間。"""
    if not _DUE_RE.fullmatch(due_at):
        raise InvalidInput("截止日格式不正確，請用 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM")
    for fmt in _DUE_FORMATS:
        try:
            datetime.strptime(due_at, fmt)
            return
        except ValueError:
            continue
    raise InvalidInput(f"截止日不是有效的日期或時間：{due_at}")


def add_todo(conn: sqlite3.Connection, title: str, due_at: str | None, now: datetime) -> Todo:
    """新增一筆待辦事項並回傳含新 id 的 Todo。"""
    title = title.strip()
    if not title:
        raise InvalidInput("待辦事項的內容不能是空的")
    if due_at is not None:
        _validate_due(due_at)
    created_at = now.strftime("%Y-%m-%dT%H:%M")
    cur = conn.execute(
        "INSERT INTO todos (title, due_at, done, created_at) VALUES (?, ?, 0, ?)",
        (title, due_at, created_at),
    )
    conn.commit()
    return Todo(id=int(cur.lastrowid), title=title, due_at=due_at, done=False)


def list_todos(
    conn: sqlite3.Connection,
    start: date | None = None,
    end: date | None = None,
    include_done: bool = False,
) -> list[Todo]:
    """依截止日由早到晚列出待辦；無截止日的排最後。指定範圍時只含截止日落在 [start, end] 內的項目。"""
    clauses: list[str] = []
    params: list[str] = []
    if start is not None or end is not None:
        clauses.append("due_at IS NOT NULL")
    if start is not None:
        clauses.append("due_at >= ?")
        params.append(start.isoformat())
    if end is not None:
        # 字串比較：'2026-12-20T14:00' < '2026-12-21'，因此上界用「end 的隔天」且採開區間。
        clauses.append("due_at < ?")
        params.append((end + timedelta(days=1)).isoformat())
    if not include_done:
        clauses.append("done = 0")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT id, title, due_at, done FROM todos {where} ORDER BY due_at IS NULL, due_at, id"
    rows = conn.execute(sql, params).fetchall()
    return [Todo(id=r["id"], title=r["title"], due_at=r["due_at"], done=bool(r["done"])) for r in rows]
