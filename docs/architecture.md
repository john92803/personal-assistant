# 架構與模組契約

本文件是各模組的介面契約。改介面前先改這份文件。

## 相依規則

1. 只有 `assistant/app.py` import `gradio`；只有 `assistant/llm.py` import `groq`。
2. 功能模組（`router`、`todo`、`ledger`、`einvoice`、`knowledge`、`persona`）不自己建立 LLM、DB 連線或讀取目前時間：
   `llm`（符合 `assistant.llm.LLM` Protocol）、`conn`（`sqlite3.Connection`）、`today`（`datetime.date`）一律由參數傳入。
3. 可預期的錯誤丟 `assistant.errors` 裡的類別（`InvalidInput`、`NotFound`、`Unavailable`），訊息用繁體中文、可直接給使用者看。
   不吞錯誤、不寫空的 `except`。
4. 日期時間字串格式：`YYYY-MM-DD` 或 `YYYY-MM-DDTHH:MM`（台北時間、不帶時區）。這兩種格式可直接用字串比較做排序與範圍查詢。
5. 金額一律為新台幣 `int`，必須 > 0。
6. 消費類別只能是 `assistant.config.CATEGORIES` 其中之一；無法判斷時用 `DEFAULT_CATEGORY`（「其他」）。

## 已完成的地基

| 檔案 | 內容 |
|---|---|
| `config.py` | `CATEGORIES`、`DEFAULT_CATEGORY`、`TIMEZONE`、`Settings`、`load_settings()`、`now()`、`today()` |
| `errors.py` | `AssistantError` → `InvalidInput` / `NotFound` / `Unavailable` |
| `llm.py` | `LLM` Protocol：`chat(messages, *, temperature) -> str`、`chat_json(messages, *, temperature) -> dict`；實作 `GroqLLM`（失敗丟 `Unavailable`） |
| `db.py` | `connect(path)`、`init_db(path)`；資料表 `todos(id, title, due_at, done, created_at)`、`expenses(id, item, amount, spent_at, category)` |

## 模組契約

### `router.py`

```python
INTENTS = ("qa", "todo_add", "todo_query", "expense_add", "expense_query", "chat")

class QAFields(BaseModel):           query: str
class TodoAddFields(BaseModel):      title: str; due_at: str | None = None
class TodoQueryFields(BaseModel):    start: date | None = None; end: date | None = None
class ExpenseEntry(BaseModel):       item: str; amount: int (>0); spent_at: str; category: str | None
class ExpenseAddFields(BaseModel):   expenses: list[ExpenseEntry]   # ≥1 筆；也接受單筆 {item, amount, spent_at}
class ExpenseQueryFields(BaseModel): start: date | None = None; end: date | None = None
                                     category: str | None = None; keyword: str | None = None
class ChatFields(BaseModel):         pass

class RouteResult(BaseModel):
    intent: str          # INTENTS 之一
    fields: BaseModel    # 對應上面的 *Fields

def route(llm, text: str, history: list[dict], today: date) -> RouteResult
```

- `history` 是 Gradio messages 格式 `[{"role": "user"|"assistant", "content": str}, ...]`，只取最後 6 則。
- 提示詞要帶入今天的日期與星期，讓「下週五」「昨天」能換算成實際日期。
- 用 `llm.chat_json`；回傳的 dict 驗證失敗（未知 intent、欄位缺漏或型別錯）時重試 1 次，
  仍失敗回傳 `RouteResult(intent="chat", fields=ChatFields())`。
- `llm` 丟出的 `Unavailable`（含 Groq JSON 模式產生失敗）不要攔，讓它往上傳。

### `todo.py`

```python
@dataclass
class Todo: id: int; title: str; due_at: str | None; done: bool

def add_todo(conn, title: str, due_at: str | None, now: datetime) -> Todo
def list_todos(conn, start: date | None = None, end: date | None = None, include_done: bool = False) -> list[Todo]
```

- `list_todos` 依 `due_at` 排序（沒有截止日的排最後）。有指定 `start`／`end` 時，只回傳截止日落在範圍內的項目（含兩端）。

### `einvoice.py`

```python
@dataclass
class InvoiceItem: name: str; quantity: float; unit_price: float
@dataclass
class Invoice: invoice_no: str; date: date; total: int; items: list[InvoiceItem]

def parse_invoice_qr(left: str, right: str | None = None) -> Invoice   # 純函式；格式錯誤丟 InvalidInput
def split_left_right(payloads: list[str]) -> tuple[str, str | None]      # 右邊的 QR 以 "**" 開頭
def decode_qr_image(image) -> list[str]                                   # numpy 影像 → QR 字串；先用 zxing-cpp，退回 OpenCV
```

### `ledger.py`

```python
@dataclass
class Expense: id: int; item: str; amount: int; spent_at: str; category: str
@dataclass
class ExpenseSummary:
    expenses: list[Expense]          # 最多 limit 筆，依 spent_at 由新到舊
    count: int                       # 符合條件的總筆數（不受 limit 影響）
    total: int                       # 符合條件的總金額
    by_category: dict[str, int]      # 各類別小計
    start: date | None; end: date | None

def classify_items(llm, items: list[str]) -> list[str]
def add_expense(conn, llm, item: str, amount: int, spent_at: str) -> Expense
def add_expenses(conn, llm, entries: list[tuple[str, int, str]], categories=None) -> list[Expense]  # 只替缺類別的呼叫 LLM
def record_from_invoice(conn, llm, payloads: list[str]) -> list[Expense]
def query_expenses(conn, start=None, end=None, category=None, keyword=None, limit: int = 20) -> ExpenseSummary
```

- `classify_items` 只呼叫一次 LLM；回傳不在 `CATEGORIES` 的值一律換成「其他」。
- `record_from_invoice`：用 `einvoice.split_left_right` + `parse_invoice_qr` 解析；每個品項存一筆，金額為 `round(數量 × 單價)`；
  沒有品項時存一筆「發票 {字軌}」，金額為總額；`spent_at` 為發票日期。

### `knowledge.py`

```python
@dataclass
class Chunk: text: str; file: str; heading: str; score: float | None = None
@dataclass
class Answer: text: str; citations: list[str]; found: bool     # citations 格式："檔名 › 章節標題"

def split_markdown(text: str, file: str, max_chars: int = 500, overlap: int = 100) -> list[Chunk]

class KnowledgeBase:
    def __init__(self, persist_dir, embedding_model: str | None = None, embedding_function=None,
                 collection: str = "lectures") -> None
    def build_index(self, lectures_dir, rebuild: bool = False) -> int
    def search(self, query: str, k: int = 4) -> list[Chunk]

def answer_question(kb, llm, question: str, system_prompt: str, k: int = 4, min_score: float = 0.3) -> Answer
```

- 依 `#`～`###` 標題切段，`heading` 是標題路徑（例如 `第三章 › 檢索增強生成`）；過長的段落再依 `max_chars` 與 `overlap` 細切。
- `build_index`：collection 已有資料且 `rebuild=False` 時直接回傳現有筆數，不重建。
- `score` 是相似度（1 − cosine distance）。全部低於 `min_score` 時回傳 `found=False`，不呼叫 LLM。

### `persona.py`

```python
SYSTEM_PROMPT: str
def format_todo_added(todo) -> str
def format_todo_list(todos, start, end) -> str
def format_expenses_added(expenses) -> str
def format_expense_summary(summary) -> str
def polish(llm, user_text: str, draft: str, facts: list[str]) -> str
def chat(llm, text: str, history: list[dict]) -> str
```

- `format_*` 是純模板，產出事實正確的草稿。
- `polish` 用 `SYSTEM_PROMPT` 把草稿改成專業助理口吻；若改寫後缺少任一 `fact`（比對前移除逗號與空白），就回傳原草稿。
  `llm` 丟 `Unavailable` 時也回傳原草稿。

### `app.py`

```python
class Assistant:
    def __init__(self, settings, llm=None, kb=None) -> None
    def respond(self, text: str, image, history: list[dict]) -> str
def build_ui(assistant) -> "gr.Blocks"      # 函式內才 import gradio
def main() -> None
```

- 有圖片時直接走 `ledger.record_from_invoice`，不經過 router。
- 統一把 `AssistantError` 轉成友善訊息。
