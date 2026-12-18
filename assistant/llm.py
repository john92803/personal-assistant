"""Groq 包裝。全專案只有這個檔案 import groq。"""
from __future__ import annotations

import json
from typing import Any, Protocol

from .errors import Unavailable

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}


class LLM(Protocol):
    """功能模組只依賴這個介面；測試時可換成假物件。"""

    def chat(self, messages: list[Message], *, temperature: float = 0.3) -> str: ...

    def chat_json(self, messages: list[Message], *, temperature: float = 0.0) -> dict[str, Any]: ...


class GroqLLM:
    def __init__(self, api_key: str, model: str, *, timeout: float = 10.0, max_retries: int = 1) -> None:
        from groq import Groq

        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=max_retries)
        self._model = model

    def _complete(self, messages: list[Message], temperature: float, json_mode: bool) -> str:
        import groq

        kwargs: dict[str, Any] = {"model": self._model, "messages": messages, "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            raise Unavailable("請求太頻繁（Groq 免費方案限流），請稍候約一分鐘再試") from exc
        except groq.NotFoundError as exc:
            raise Unavailable(f"找不到模型 {self._model}，請用 PA_CHAT_MODEL 換成 Groq 目前提供的模型") from exc
        except groq.APIError as exc:  # 逾時、連線、其他 4xx/5xx
            raise Unavailable(f"Groq 服務暫時無法使用：{type(exc).__name__}") from exc
        content = resp.choices[0].message.content
        if not content:
            raise Unavailable("Groq 回傳空內容")
        return content

    def chat(self, messages: list[Message], *, temperature: float = 0.3) -> str:
        return self._complete(messages, temperature, json_mode=False)

    def chat_json(self, messages: list[Message], *, temperature: float = 0.0) -> dict[str, Any]:
        text = self._complete(messages, temperature, json_mode=True)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise Unavailable("Groq 回傳的 JSON 無法解析") from exc
        if not isinstance(data, dict):
            # 模型偶爾回傳陣列：包起來交給呼叫端驗證（router 會要求重試），不當成連線失敗
            return {"_invalid_output": data}
        return data
