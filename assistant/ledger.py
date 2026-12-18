"""記帳：消費分類、寫入、發票記帳與查詢。"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from . import config, einvoice
from .errors import InvalidInput

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(T\d{2}:\d{2})?")


@dataclass
class Expense:
    id: int
    item: str
    amount: int
    spent_at: str
    category: str


@dataclass
class ExpenseSummary:
    expenses: list[Expense]
    count: int
    total: int
    by_category: dict[str, int] = field(default_factory=dict)
    start: date | None = None
    end: date | None = None


def classify_items(llm, items: list[str]) -> list[str]:
    """一次呼叫 LLM 替所有品項分類；不合法的值換成預設類別。"""
    if not items:
        return []
    listing = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(items))
    prompt = (
        f"請把下列消費品項各分到一個類別，類別只能是：{'、'.join(config.CATEGORIES)}。\n"
        f"無法判斷時用「{config.DEFAULT_CATEGORY}」。\n"
        '只輸出 JSON：{"categories": [...]}，陣列長度與順序必須和品項一致。\n\n'
        f"品項：\n{listing}"
    )
    data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.0)
    raw = data.get("categories")
    if not isinstance(raw, list) or len(raw) != len(items):
        return [config.DEFAULT_CATEGORY] * len(items)
    return [c if isinstance(c, str) and c in config.CATEGORIES else config.DEFAULT_CATEGORY for c in raw]


def _validate(item: str, amount: int, spent_at: str) -> tuple[str, int, str]:
    item = item.strip() if isinstance(item, str) else ""
    if not item:
        raise InvalidInput("消費項目不能是空白")
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise InvalidInput(f"金額必須是大於 0 的整數（{item}）")
    spent_at = spent_at.strip() if isinstance(spent_at, str) else ""
    fmt = "%Y-%m-%dT%H:%M" if "T" in spent_at else "%Y-%m-%d"
    try:
        if not _DATE_RE.fullmatch(spent_at):
            raise ValueError(spent_at)
        datetime.strptime(spent_at, fmt)
    except ValueError as exc:
        raise InvalidInput(f"消費時間格式不正確：{spent_at or '空白'}，請用 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM") from exc
    return item, amount, spent_at


def add_expenses(conn: sqlite3.Connection, llm, entries: list[tuple[str, int, str]],
                 categories: list[str | None] | None = None) -> list[Expense]:
    """先驗證全部，再分類、寫入、單次 commit。

    categories 可事先提供（例如路由時已分類）；只有缺少或不合法的才呼叫 LLM 分類。
    """
    rows = [_validate(*e) for e in entries]
    given = list(categories or [])[: len(rows)]
    given += [None] * (len(rows) - len(given))
    given = [c if c in config.CATEGORIES else None for c in given]
    missing = [i for i, c in enumerate(given) if c is None]
    if missing:
        for i, c in zip(missing, classify_items(llm, [rows[i][0] for i in missing])):
            given[i] = c
    categories = given
    result: list[Expense] = []
    for (item, amount, spent_at), category in zip(rows, categories):
        cur = conn.execute(
            "INSERT INTO expenses (item, amount, spent_at, category) VALUES (?, ?, ?, ?)",
            (item, amount, spent_at, category),
        )
        result.append(Expense(cur.lastrowid, item, amount, spent_at, category))
    conn.commit()
    return result


def add_expense(conn: sqlite3.Connection, llm, item: str, amount: int, spent_at: str) -> Expense:
    return add_expenses(conn, llm, [(item, amount, spent_at)])[0]


def record_from_invoice(conn: sqlite3.Connection, llm, payloads: list[str]) -> list[Expense]:
    """解析發票 QR 並逐品項記帳；沒有可用品項時以總額記一筆。"""
    left, right = einvoice.split_left_right(payloads)
    invoice = einvoice.parse_invoice_qr(left, right)
    spent_at = invoice.date.isoformat()
    entries = []
    for it in invoice.items:
        amount = round(it.quantity * it.unit_price)
        if amount > 0:
            entries.append((it.name, amount, spent_at))
    if not entries:
        entries = [(f"發票 {invoice.invoice_no}", invoice.total, spent_at)]
    return add_expenses(conn, llm, entries)


def query_expenses(
    conn: sqlite3.Connection,
    start: date | None = None,
    end: date | None = None,
    category: str | None = None,
    keyword: str | None = None,
    limit: int = 20,
) -> ExpenseSummary:
    """依條件查詢；明細最多 limit 筆，統計涵蓋所有符合的資料。"""
    conds: list[str] = []
    params: list[object] = []
    if start is not None:
        conds.append("spent_at >= ?")
        params.append(start.isoformat())
    if end is not None:
        conds.append("spent_at < ?")
        params.append((end + timedelta(days=1)).isoformat())
    if category:
        conds.append("category = ?")
        params.append(category)
    if keyword:
        escaped = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        conds.append("item LIKE ? ESCAPE '\\'")
        params.append(f"%{escaped}%")
    where = f"WHERE {' AND '.join(conds)}" if conds else ""
    agg = conn.execute(
        f"SELECT category, COUNT(*), SUM(amount) FROM expenses {where} GROUP BY category", params
    ).fetchall()
    rows = conn.execute(
        f"SELECT id, item, amount, spent_at, category FROM expenses {where} "
        "ORDER BY spent_at DESC, id DESC LIMIT ?",
        [*params, max(limit, 0)],
    ).fetchall()
    return ExpenseSummary(
        expenses=[Expense(r[0], r[1], r[2], r[3], r[4]) for r in rows],
        count=sum(r[1] for r in agg),
        total=sum(r[2] for r in agg),
        by_category={r[0]: r[2] for r in agg},
        start=start,
        end=end,
    )
