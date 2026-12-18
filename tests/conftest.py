"""共用測試設施：FakeLLM、暫存資料庫、決定性的假 embedding。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from chromadb import EmbeddingFunction

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant import db  # noqa: E402


class FakeLLM:
    """依序回傳預先排好的回應；回應若是 Exception 實例就丟出。記錄每次呼叫。"""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def queue(self, *responses):
        self.responses.extend(responses)

    def _next(self, kind, messages, temperature):
        self.calls.append({"kind": kind, "messages": [dict(m) for m in messages], "temperature": temperature})
        if not self.responses:
            raise AssertionError("FakeLLM 沒有排好的回應了")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def chat(self, messages, *, temperature=0.3):
        return self._next("chat", messages, temperature)

    def chat_json(self, messages, *, temperature=0.0):
        return self._next("chat_json", messages, temperature)


class FakeEmbedding(EmbeddingFunction):
    """字元袋雜湊成固定維度向量：共用字元越多越相似。"""

    DIM = 128

    def __init__(self):
        pass

    def __call__(self, input):
        out = []
        for text in input:
            v = np.zeros(self.DIM, dtype=np.float32)
            for ch in text:
                if ch.isspace():
                    continue
                v[ord(ch) % self.DIM] += 1.0
            n = np.linalg.norm(v)
            if n == 0:
                v[0] = 1.0
                n = 1.0
            out.append(v / n)
        return out

    @staticmethod
    def name():
        return "fake-bag-of-chars"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FakeEmbedding()

    def default_space(self):
        return "cosine"


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_embedding():
    return FakeEmbedding()


@pytest.fixture
def db_conn(tmp_path):
    path = tmp_path / "test.db"
    db.init_db(path)
    conn = db.connect(path)
    try:
        yield conn
    finally:
        conn.close()
