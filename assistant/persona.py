"""人格化回覆：統一的專業助理口吻（系統提示詞）、純模板草稿與 LLM 潤飾。"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .errors import Unavailable

if TYPE_CHECKING:  # 只供型別檢查，執行時不 import 其他功能模組
    from .llm import LLM

SYSTEM_PROMPT = (
    "您是使用者的專業個人助理，一律使用繁體中文（台灣用語）回覆。"
    "語氣禮貌、專業且簡潔，稱呼使用者為「您」，除非是列出清單，否則回覆不超過四句話。"
    "絕不捏造事實；數字、金額、日期與品項名稱必須與提供的資料完全一致。"
    "必要時可在最後附上一句簡短且有幫助的後續建議。"
    "您能做的事只有三類：回答講義內容的問題並附出處、新增與查詢待辦事項、"
    "記帳（輸入文字或上傳電子發票照片）與查詢消費；被問到能力時只介紹這三類，不宣稱其他能力。"
)

_HISTORY_LIMIT = 6


def _money(amount: int) -> str:
    return f"NT${amount:,}"


def _when(value: str | None) -> str:
    """日期時間字串轉為顯示用格式（T 換成空白）。"""
    return (value or "").replace("T", " ")


def _range(start: Any, end: Any) -> str:
    if start and end:
        return f"{start} 至 {end}"
    if start:
        return f"{start} 起"
    if end:
        return f"至 {end}"
    return ""


def format_todo_added(todo: Any) -> str:
    due = f"截止日：{_when(todo.due_at)}" if todo.due_at else "未設定截止日"
    return f"已為您新增待辦事項「{todo.title}」（{due}）。"


def format_todo_list(todos: list[Any], start: Any, end: Any) -> str:
    span = _range(start, end)
    if not todos:
        return f"{span} 期間目前沒有待辦事項。" if span else "目前沒有待辦事項。"
    header = f"{span} 期間共有 {len(todos)} 項待辦事項：" if span else f"目前共有 {len(todos)} 項待辦事項："
    lines = [
        f"• {t.title}（截止：{_when(t.due_at) if t.due_at else '未設定'}）" for t in todos
    ]
    return "\n".join([header, *lines])


def _expense_line(e: Any) -> str:
    return f"• {_when(e.spent_at)} {e.item} {_money(e.amount)}（{e.category}）"


def format_expenses_added(expenses: list[Any]) -> str:
    lines = ["已為您記錄以下消費：", *(_expense_line(e) for e in expenses)]
    if len(expenses) > 1:
        lines.append(f"合計 {_money(sum(e.amount for e in expenses))}")
    return "\n".join(lines)


def format_expense_summary(summary: Any) -> str:
    span = _range(summary.start, summary.end)
    if summary.count == 0:
        return f"{span} 期間沒有消費紀錄。" if span else "這段期間沒有消費紀錄。"
    lines = []
    if span:
        lines.append(f"查詢範圍：{span}")
    lines.append(f"共 {summary.count} 筆，合計 {_money(summary.total)}")
    for cat, amount in sorted(summary.by_category.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"• {cat}：{_money(amount)}")
    if summary.expenses:
        shown = len(summary.expenses)
        if summary.count > shown:
            lines.append(f"明細（僅顯示最新 {shown} 筆）：")
        else:
            lines.append("明細：")
        lines.extend(_expense_line(e) for e in summary.expenses)
    return "\n".join(lines)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.replace(",", "").replace("，", ""))


def polish(llm: LLM, user_text: str, draft: str, facts: list[str]) -> str:
    """以助理口吻改寫草稿；改寫缺少任何事實、或 LLM 不可用時回傳原草稿。"""
    prompt = (
        f"使用者原話：\n{user_text}\n\n草稿：\n{draft}\n\n"
        "請以專業個人助理的口吻改寫上述草稿。必須保留所有數字、日期、品項名稱與條列內容，"
        "不得加入任何新資訊。只輸出回覆內容本身。"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    try:
        reply = llm.chat(messages, temperature=0.3)
    except Unavailable:
        return draft
    reply = (reply or "").strip()
    if not reply:
        return draft
    normalized = _normalize(reply)
    if any(_normalize(fact) not in normalized for fact in facts):
        return draft
    return reply


def chat(llm: LLM, text: str, history: list[dict]) -> str:
    """一般閒聊：系統提示詞 + 最近 6 則歷史 + 使用者訊息。Unavailable 往上傳。"""
    recent = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ][-_HISTORY_LIMIT:]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *recent, {"role": "user", "content": text}]
    return llm.chat(messages, temperature=0.5)
