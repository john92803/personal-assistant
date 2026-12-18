"""意圖路由：用 LLM 判斷使用者訊息屬於哪種意圖，並抽出對應欄位。"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .config import CATEGORIES
from .llm import LLM

INTENTS = ("qa", "todo_add", "todo_query", "expense_add", "expense_query", "chat")
_WEEKDAYS = "一二三四五六日"
_HISTORY_LIMIT = 6


def _clean(value: Any) -> Any:
    """去除字串前後空白；空字串視為 None。"""
    if isinstance(value, str):
        return value.strip() or None
    return value


def _required(value: Any) -> Any:
    """必填字串：去除空白後不可為空。"""
    value = _clean(value)
    if value is None:
        raise ValueError("不可為空")
    return value


class QAFields(BaseModel):
    query: str

    _v = field_validator("query", mode="before")(_required)


class TodoAddFields(BaseModel):
    title: str
    due_at: str | None = None

    _title = field_validator("title", mode="before")(_required)
    _due = field_validator("due_at", mode="before")(_clean)


class TodoQueryFields(BaseModel):
    start: date | None = None
    end: date | None = None


class ExpenseEntry(BaseModel):
    item: str
    amount: int
    spent_at: str
    category: str | None = None  # 路由時順便分類，省一次 LLM 呼叫；不合法就留給 ledger 再分類

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, v: Any) -> str | None:
        v = _clean(v)
        return v if v in CATEGORIES else None

    _item = field_validator("item", mode="before")(_required)
    _spent = field_validator("spent_at", mode="before")(_required)

    @field_validator("amount")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("金額必須大於 0")
        return v


class ExpenseAddFields(BaseModel):
    """一句話可以記多筆消費。"""

    expenses: list[ExpenseEntry] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _accept_single(cls, v: Any) -> Any:
        # 相容單筆格式 {"item", "amount", "spent_at"}
        if isinstance(v, dict) and "expenses" not in v and "item" in v:
            return {"expenses": [v]}
        return v


class ExpenseQueryFields(BaseModel):
    start: date | None = None
    end: date | None = None
    category: str | None = None
    keyword: str | None = None

    _kw = field_validator("keyword", mode="before")(_clean)

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, v: Any) -> str | None:
        v = _clean(v)
        return v if v in CATEGORIES else None  # 不在類別清單內就當作沒指定


class ChatFields(BaseModel):
    pass


class RouteResult(BaseModel):
    intent: str
    fields: BaseModel


_FIELD_MODELS: dict[str, type[BaseModel]] = {
    "qa": QAFields,
    "todo_add": TodoAddFields,
    "todo_query": TodoQueryFields,
    "expense_add": ExpenseAddFields,
    "expense_query": ExpenseQueryFields,
    "chat": ChatFields,
}


def _week_line(label: str, monday: date) -> str:
    days = "、".join(f"{_WEEKDAYS[i]} {(monday + timedelta(days=i)).isoformat()}" for i in range(7))
    return f"- {label}（{monday.isoformat()} ~ {(monday + timedelta(days=6)).isoformat()}）：{days}"


def _month_range(first: date) -> str:
    nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    return f"{first.isoformat()} ~ {(nxt - timedelta(days=1)).isoformat()}"


def _date_reference(today: date) -> str:
    """由程式算好常用相對日期，避免模型自己算錯。週一為一週的開始。"""
    monday = today - timedelta(days=today.weekday())
    this_month = today.replace(day=1)
    last_month = (this_month - timedelta(days=1)).replace(day=1)
    return "\n".join([
        f"- 昨天 {(today - timedelta(days=1)).isoformat()}、今天 {today.isoformat()}、"
        f"明天 {(today + timedelta(days=1)).isoformat()}、後天 {(today + timedelta(days=2)).isoformat()}",
        _week_line("上週", monday - timedelta(days=7)),
        _week_line("本週", monday),
        _week_line("下週", monday + timedelta(days=7)),
        f"- 本月：{_month_range(this_month)}；上個月：{_month_range(last_month)}；"
        f"今年：{today.year}-01-01 ~ {today.year}-12-31",
    ])


def _system_prompt(today: date) -> str:
    return f"""你是個人助理的「意圖路由器」，只輸出 JSON，格式為 {{"intent": "...", "fields": {{...}}}}。
今天是 {today.isoformat()} 星期{_WEEKDAYS[today.weekday()]}（台北時間）。

日期對照表（直接查表，不要自己推算）：
{_date_reference(today)}

意圖與欄位：
1. qa：詢問講義、課程內容的知識問題。fields: {{"query": 問題字串}}
2. todo_add：新增待辦。fields: {{"title": 事項, "due_at": 截止時間或 null}}
3. todo_query：查詢待辦。fields: {{"start": 起日或 null, "end": 迄日或 null}}
4. expense_add：記一筆或多筆消費。fields: {{"expenses": [{{"item": 品項, "amount": 新台幣正整數, "spent_at": 消費時間, "category": 類別}}, ...]}}
   一句話提到幾筆消費，就在 expenses 陣列放幾筆；category 從下面的類別清單挑最合適的一個。
5. expense_query：查詢消費。fields: {{"start": 起日或 null, "end": 迄日或 null, "category": 類別或 null, "keyword": 關鍵字或 null}}
   category 只能是：{"、".join(CATEGORIES)}；只有使用者明確說出類別（如餐飲、交通）才填，否則用 null。
   使用者提到具體品項（如咖啡、書）時放進 keyword。
6. chat：閒聊、問候，或不屬於以上的內容。fields: {{}}

日期規則：
- 把「昨天、明天、下週五、這週、這個月、上個月」依今天換算成實際日期。
- 日期一律用 YYYY-MM-DD；有提到幾點才用 YYYY-MM-DDTHH:MM。
- 整個輸出必須是「單一」JSON 物件，不可以是陣列；多筆消費一律放在 fields.expenses。
- expense_add 的 spent_at 沒提到時間就用今天的日期；todo_add 的 due_at 沒提到可為 null。
- todo_query / expense_query 的「這週、這個月」等詞，轉成 start 與 end（含兩端）。
- 週一為一週的開始。

範例（假設今天是 2026-12-18 星期五）：
使用者：RAG 是什麼？
{{"intent": "qa", "fields": {{"query": "RAG 是什麼"}}}}
使用者：下週五下午三點提醒我交報告
{{"intent": "todo_add", "fields": {{"title": "交報告", "due_at": "2026-12-25T15:00"}}}}
使用者：這週有哪些待辦？
{{"intent": "todo_query", "fields": {{"start": "2026-12-14", "end": "2026-12-20"}}}}
使用者：昨天午餐花了 120
{{"intent": "expense_add", "fields": {{"expenses": [{{"item": "午餐", "amount": 120, "spent_at": "2026-12-17", "category": "餐飲"}}]}}}}
使用者：今天早餐蛋餅 60，晚上看電影 300
{{"intent": "expense_add", "fields": {{"expenses": [{{"item": "蛋餅", "amount": 60, "spent_at": "2026-12-18", "category": "餐飲"}}, {{"item": "看電影", "amount": 300, "spent_at": "2026-12-18", "category": "娛樂"}}]}}}}
使用者：今天要做什麼？
{{"intent": "todo_query", "fields": {{"start": "2026-12-18", "end": "2026-12-18"}}}}
使用者：這個月餐飲花多少？
{{"intent": "expense_query", "fields": {{"start": "2026-12-01", "end": "2026-12-31", "category": "餐飲", "keyword": null}}}}
使用者：你好
{{"intent": "chat", "fields": {{}}}}"""


def _recent_history(history: list[dict]) -> list[dict[str, str]]:
    kept = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]
    return kept[-_HISTORY_LIMIT:]


def _validate(data: dict[str, Any]) -> RouteResult:
    """驗證 LLM 回傳的 dict；失敗丟 ValueError / ValidationError。"""
    if "_invalid_output" in data:
        raise ValueError("輸出必須是單一 JSON 物件（不是陣列）；多筆消費請放在 fields.expenses")
    intent = data.get("intent")
    model = _FIELD_MODELS.get(intent) if isinstance(intent, str) else None
    if model is None:
        raise ValueError(f"未知的 intent：{intent!r}，必須是 {', '.join(INTENTS)} 之一")
    fields = data.get("fields")
    if fields is None and intent == "chat":
        fields = {}
    return RouteResult(intent=intent, fields=model.model_validate(fields))


def route(llm: LLM, text: str, history: list[dict], today: date) -> RouteResult:
    """判斷意圖並抽出欄位；驗證失敗重試一次，仍失敗則視為閒聊。Unavailable 不攔截。"""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _system_prompt(today)},
        *_recent_history(history),
        {"role": "user", "content": text},
    ]
    data = llm.chat_json(messages, temperature=0)
    try:
        return _validate(data)
    except (ValueError, ValidationError) as exc:
        messages += [
            {"role": "assistant", "content": str(data)},
            {"role": "user", "content": f"你的輸出驗證失敗：{exc}\n請修正後只輸出符合格式的 JSON。"},
        ]
    try:
        return _validate(llm.chat_json(messages, temperature=0))
    except (ValueError, ValidationError):
        return RouteResult(intent="chat", fields=ChatFields())
