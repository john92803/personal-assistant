# 個人助理

以 Groq LLM + Gradio 打造的個人助理，設計在 Google Colab 執行。功能：

- **講義問答（RAG）**：從 Markdown 講義檢索相關段落，回答並附上出處。
- **待辦事項**：用自然語言新增、依日期區間查詢。
- **記帳**：輸入文字（如「午餐 120」）或上傳台灣電子發票 QR 照片，自動分類（餐飲、交通、購物、娛樂、居住、醫療、教育、其他），可依日期、類別、關鍵字查詢。
- **專業助理口吻**：所有回覆統一人格設定。

## 架構

```mermaid
flowchart LR
    A[文字 / 發票圖片] --> B{意圖路由器<br/>router}
    B -->|qa| C[knowledge<br/>RAG + 出處]
    B -->|todo_add / todo_query| D[todo<br/>SQLite]
    B -->|expense_add / expense_query| E[ledger<br/>SQLite + 分類]
    B -->|chat| F[persona]
    A -->|圖片| G[einvoice QR] --> E
    C --> F
    D --> F
    E --> F
    F --> H[Gradio 回覆]
```

模組契約與相依規則見 [docs/architecture.md](docs/architecture.md)。

## Colab 快速開始

1. 開啟 [assistant.ipynb](https://colab.research.google.com/github/john92803/personal-assistant/blob/main/assistant.ipynb)。
2. 左側 🔑 Secrets 新增名稱為 `Groq` 的金鑰（值為您的 Groq API 金鑰），並開啟筆記本存取權。
3. 依序執行 4 個儲存格：安裝、掛載 Drive 與設定、建立索引、啟動介面。

## 範例語句

| 意圖 | 範例 |
|---|---|
| 講義問答 | 「什麼是檢索增強生成？」 |
| 新增待辦 | 「下週五前交報告」 |
| 查詢待辦 | 「這週有哪些待辦？」 |
| 記帳 | 「午餐 120」「昨天搭捷運 35」 |
| 查詢消費 | 「這個月餐飲花了多少？」 |
| 發票 | 上傳電子發票照片（左右兩個 QR Code 需入鏡） |
| 閒聊 | 「早安」 |

## 新增講義

把 `.md` 檔放進 Drive 的 `personal-assistant-data/lectures/`，然後在筆記本執行
`assistant.knowledge_base().build_index(settings.lectures_dir, rebuild=True)` 重建索引。

## 本機開發

```bash
pip install -r requirements-dev.txt
GROQ_API_KEY=... python -m assistant.app        # 可加 --share、--data-dir、--build-index
pytest
```

## 環境變數

| 變數 | 說明 | 預設 |
|---|---|---|
| `GROQ_API_KEY` | Groq 金鑰（本機用；Colab 改用 Secrets 的 `Groq`） | 必填 |
| `PA_DATA_DIR` | 資料夾（資料庫、索引） | `data` |
| `PA_LECTURES_DIR` | 講義資料夾 | `$PA_DATA_DIR/lectures` |
| `PA_CHAT_MODEL` | Groq 模型，可用逗號列多個；前一個被限流就自動換下一個 | `openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b` |
| `PA_EMBEDDING_MODEL` | 嵌入模型 | `paraphrase-multilingual-MiniLM-L12-v2` |

## 專案結構

```
assistant/   config, errors, llm, db, router, todo, ledger, einvoice, knowledge, persona, app
assistant.ipynb   Colab 筆記本
data/lectures/    範例講義
docs/             架構文件
tests/            測試
```

## 已知限制

- 電子發票 QR 格式是依記憶實作，尚未對照財政部官方規格；已用一張實際的電子發票照片驗證可正確讀出品項與金額。
- 一則訊息只處理一個意圖。
- 同一張發票掃描兩次會記錄兩次。
- Gradio 分享連結是公開的，沒有密碼保護。
