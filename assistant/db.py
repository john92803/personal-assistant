"""SQLite 連線與建表。schema 版本記在 PRAGMA user_version。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS todos (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT    NOT NULL,
    due_at     TEXT,                       -- 'YYYY-MM-DD' 或 'YYYY-MM-DDTHH:MM'，可為空
    done       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS expenses (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    item     TEXT    NOT NULL,
    amount   INTEGER NOT NULL CHECK (amount > 0),  -- 新台幣整數
    spent_at TEXT    NOT NULL,                     -- 'YYYY-MM-DD' 或 'YYYY-MM-DDTHH:MM'
    category TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_expenses_spent_at ON expenses(spent_at);
CREATE INDEX IF NOT EXISTS idx_todos_due_at ON todos(due_at);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """每次操作開一條新連線；呼叫端用 `with closing(connect(p)) as conn:` 並自行 commit。"""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version < SCHEMA_VERSION:
            conn.executescript(_SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.commit()
    finally:
        conn.close()
