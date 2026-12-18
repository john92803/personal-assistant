"""設定讀取：API key、模型、資料路徑、消費類別、時區。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CATEGORIES: tuple[str, ...] = ("餐飲", "交通", "購物", "娛樂", "居住", "醫療", "教育", "其他")
DEFAULT_CATEGORY = "其他"
TIMEZONE = ZoneInfo("Asia/Taipei")
COLAB_SECRET_NAME = "Groq"  # Colab 左側 🔑 Secrets 中金鑰的名稱

# 依序嘗試，前一個被限流（免費方案每個模型每天 100 次）就換下一個。
# 2026-12 實測：gpt-oss-120b 路由評估 30/30；llama-3.3-70b-versatile 已下架。
DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    chat_model: str  # 一個或多個模型，以逗號分隔
    embedding_model: str
    data_dir: Path
    lectures_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.db"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


def _read_api_key() -> tuple[str, str]:
    """回傳 (金鑰, 讀不到時的原因)。"""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key, ""
    try:
        from google.colab import userdata  # type: ignore
    except ImportError:
        return "", "不在 Colab 環境，且沒有設定環境變數 GROQ_API_KEY"
    try:
        return (userdata.get(COLAB_SECRET_NAME) or "").strip(), "Secret 的值是空的"
    except Exception as exc:  # 例如 SecretNotFoundError、NotebookAccessError
        return "", f"{type(exc).__name__}: {exc}"


def load_settings(data_dir: str | Path | None = None, lectures_dir: str | Path | None = None) -> Settings:
    """依序採用：函式參數 > 環境變數 > 預設值。"""
    key, reason = _read_api_key()
    if not key:
        raise RuntimeError(
            f"找不到 Groq 金鑰（{reason}）。請在 Colab 左側 🔑 Secrets 新增名稱為「{COLAB_SECRET_NAME}」的金鑰，"
            "並打開該列的「筆記本存取權」開關；本機執行則設定環境變數 GROQ_API_KEY。"
        )
    data = Path(data_dir or os.environ.get("PA_DATA_DIR", "data"))
    lectures = Path(lectures_dir or os.environ.get("PA_LECTURES_DIR", data / "lectures"))
    data.mkdir(parents=True, exist_ok=True)
    return Settings(
        groq_api_key=key,
        chat_model=os.environ.get("PA_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        embedding_model=os.environ.get("PA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        data_dir=data,
        lectures_dir=lectures,
    )


def now() -> datetime:
    """台北時間的現在時刻。功能模組不要直接呼叫，改由參數傳入，方便測試。"""
    return datetime.now(TIMEZONE)


def today() -> date:
    return now().date()
