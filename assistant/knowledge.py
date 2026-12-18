"""講義知識庫：Markdown 切段、Chroma 向量檢索、附出處的問答。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .errors import NotFound
from .llm import LLM

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_BREAKS = "。！？\n"
NOT_FOUND_TEXT = "講義中沒有找到相關內容，換個問法或確認講義是否已匯入。"


@dataclass
class Chunk:
    text: str
    file: str
    heading: str
    score: float | None = None


@dataclass
class Answer:
    text: str
    citations: list[str]
    found: bool


def _windows(body: str, max_chars: int, overlap: int) -> list[str]:
    """把過長內文切成帶重疊的視窗，盡量在段落或句尾切開。"""
    if len(body) <= max_chars:
        return [body]
    out: list[str] = []
    start = 0
    while start < len(body):
        end = min(start + max_chars, len(body))
        if end < len(body):
            # 在視窗後半段找最近的斷點
            cut = max(body.rfind(c, start + max_chars // 2, end) for c in _BREAKS)
            if cut != -1:
                end = cut + 1
        piece = body[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(body):
            break
        start = max(end - overlap, start + 1)
    return out


def split_markdown(text: str, file: str, max_chars: int = 500, overlap: int = 100) -> list[Chunk]:
    """依 #～### 標題切段；標題路徑以「 › 」連接，過長段落再細切。"""
    stem = Path(file).stem
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = [(stem, [])]
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            level = len(m.group(1))
            path = [p for p in path if p[0] < level] + [(level, m.group(2))]
            sections.append((" › ".join(t for _, t in path), []))
        else:
            sections[-1][1].append(line)
    chunks: list[Chunk] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            chunks += [Chunk(w, file, heading) for w in _windows(body, max_chars, overlap)]
    return chunks


class KnowledgeBase:
    def __init__(self, persist_dir, embedding_model: str | None = None, embedding_function=None,
                 collection: str = "lectures") -> None:
        import chromadb

        if embedding_function is None:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            embedding_function = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._ef = embedding_function
        self._name = collection
        self._col = self._open()

    def _open(self):
        return self._client.get_or_create_collection(
            self._name, embedding_function=self._ef, configuration={"hnsw": {"space": "cosine"}}
        )

    def build_index(self, lectures_dir, rebuild: bool = False) -> int:
        """索引講義資料夾內所有 .md；已有資料且未要求重建時直接回傳現有筆數。"""
        root = Path(lectures_dir)
        if not root.is_dir():
            raise NotFound(f"找不到講義資料夾：{root}")
        if rebuild:
            self._client.delete_collection(self._name)
            self._col = self._open()
        elif self._col.count() > 0:
            return self._col.count()
        chunks: list[Chunk] = []
        ids: list[str] = []
        for path in sorted(root.rglob("*.md")):
            rel = path.relative_to(root).as_posix()
            for i, c in enumerate(split_markdown(path.read_text(encoding="utf-8"), rel)):
                chunks.append(c)
                ids.append(f"{rel}#{i}")
        for s in range(0, len(chunks), 64):
            part = chunks[s:s + 64]
            self._col.add(
                ids=ids[s:s + 64],
                documents=[c.text for c in part],
                metadatas=[{"file": c.file, "heading": c.heading} for c in part],
            )
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        total = self._col.count()
        if total == 0:
            return []
        res = self._col.query(query_texts=[query], n_results=min(k, total))
        return [
            Chunk(doc, meta["file"], meta["heading"], 1 - dist)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]


def answer_question(kb: KnowledgeBase, llm: LLM, question: str, system_prompt: str,
                    k: int = 4, min_score: float = 0.3) -> Answer:
    """檢索講義並回答；沒有足夠相關的段落時不呼叫 LLM。"""
    kept = [c for c in kb.search(question, k) if c.score is not None and c.score >= min_score]
    if not kept:
        return Answer(NOT_FOUND_TEXT, [], False)
    passages = "\n\n".join(f"[{i}] ({c.file} › {c.heading})\n{c.text}" for i, c in enumerate(kept, 1))
    user = (
        f"以下是從講義檢索到的段落：\n\n{passages}\n\n問題：{question}\n\n"
        "請只根據上述段落回答；若段落沒有提到答案，請直接說明講義中沒有相關內容。"
        "回答要精簡，不可捏造段落以外的資訊。請使用繁體中文。"
    )
    text = llm.chat([{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
                    temperature=0.2)
    citations = list(dict.fromkeys(f"{c.file} › {c.heading}" for c in kept))
    return Answer(text, citations, True)
