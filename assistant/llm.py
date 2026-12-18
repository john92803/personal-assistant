"""Groq 包裝。全專案只有這個檔案 import groq。"""
from __future__ import annotations

import json
import re
from typing import Any, Protocol

from .errors import Unavailable

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}


class LLM(Protocol):
    """功能模組只依賴這個介面；測試時可換成假物件。"""

    def chat(self, messages: list[Message], *, temperature: float = 0.3) -> str: ...

    def chat_json(self, messages: list[Message], *, temperature: float = 0.0) -> dict[str, Any]: ...


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class GroqLLM:
    """依序嘗試多個模型：前一個被限流、下架或暫時故障時自動換下一個。

    Groq 免費方案每個模型各有每日額度，多個模型輪替可增加每天可用的次數。
    """

    def __init__(self, api_key: str, model: str | list[str], *, timeout: float = 15.0) -> None:
        from groq import Groq

        models = model.split(",") if isinstance(model, str) else list(model)
        self._models = [m.strip() for m in models if m.strip()]
        if not self._models:
            raise ValueError("至少需要一個模型名稱")
        # 不讓 SDK 自己重試：失敗就直接換下一個模型，回應比較快
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=0)

    def _complete(self, messages: list[Message], temperature: float, json_mode: bool) -> str:
        import groq

        failures: list[str] = []
        rate_limited = 0
        for model in self._models:
            kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
                raise Unavailable("Groq 金鑰無效或沒有權限，請檢查 Colab Secrets 的金鑰") from exc
            except groq.APIError as exc:  # 限流、模型下架、逾時、連線、5xx：換下一個模型
                rate_limited += isinstance(exc, groq.RateLimitError)
                failures.append(f"{model}: {type(exc).__name__}")
                continue
            content = _THINK.sub("", resp.choices[0].message.content or "").strip()
            if content:
                return content
            failures.append(f"{model}: 空回應")
        if rate_limited == len(self._models):
            raise Unavailable("所有模型的免費額度都暫時用完了（Groq 限流），請稍後再試")
        raise Unavailable("Groq 服務暫時無法使用（" + "；".join(failures) + "）")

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
