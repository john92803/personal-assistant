import pytest

from assistant.errors import NotFound
from assistant.knowledge import (NOT_FOUND_TEXT, KnowledgeBase, answer_question, split_markdown)
from tests.conftest import FakeLLM


def test_preamble_uses_file_stem():
    chunks = split_markdown("前言內容\n\n# 標題\n正文", "dir/01_intro.md")
    assert chunks[0].heading == "01_intro"
    assert chunks[0].text == "前言內容"
    assert chunks[0].file == "dir/01_intro.md"
    assert chunks[1].heading == "標題"


def test_heading_path_joined():
    md = "# 第三章\n\n## 檢索增強生成\n\n### 流程\n內容A\n\n## 其他\n內容B\n"
    chunks = split_markdown(md, "a.md")
    assert [c.heading for c in chunks] == ["第三章 › 檢索增強生成 › 流程", "第三章 › 其他"]


def test_hash_in_code_fence_ignored():
    md = "# 標題\n```python\n# 這是註解\nx = 1\n```\n後文"
    chunks = split_markdown(md, "a.md")
    assert len(chunks) == 1
    assert "# 這是註解" in chunks[0].text
    assert chunks[0].heading == "標題"


def test_empty_sections_dropped():
    md = "# A\n\n# B\n內容\n\n## C\n\n"
    chunks = split_markdown(md, "a.md")
    assert [c.heading for c in chunks] == ["B"]


def test_h4_not_a_split_point():
    chunks = split_markdown("# A\n#### 小標\n內文", "a.md")
    assert len(chunks) == 1 and "#### 小標" in chunks[0].text


def test_long_section_windowed_with_overlap():
    body = "".join(f"第{i:03d}句內容很長很長。" for i in range(60))
    chunks = split_markdown(f"# T\n{body}", "a.md", max_chars=100, overlap=20)
    assert len(chunks) > 3
    assert all(len(c.text) <= 100 for c in chunks)
    assert all(c.heading == "T" for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert a.text[-5:] in b.text or b.text[:5] in a.text  # 相鄰視窗有重疊
    assert chunks[0].text.startswith("第000句")
    assert chunks[-1].text.endswith("第059句內容很長很長。")


def test_long_section_without_breaks_still_bounded():
    chunks = split_markdown("# T\n" + "字" * 1000, "a.md", max_chars=200, overlap=50)
    assert all(len(c.text) <= 200 for c in chunks)
    assert len(chunks) >= 5


@pytest.fixture
def lectures(tmp_path):
    d = tmp_path / "lectures"
    d.mkdir()
    (d / "a.md").write_text("# 貓咪\n## 飲食\n貓咪喜歡吃魚和雞肉罐頭\n\n## 睡眠\n貓咪每天睡很久\n", encoding="utf-8")
    (d / "b.md").write_text("# 程式\n## 變數\nPython 變數不需要宣告型別 variable\n", encoding="utf-8")
    return d


@pytest.fixture
def kb(tmp_path, fake_embedding):
    return KnowledgeBase(tmp_path / "chroma", embedding_function=fake_embedding)


def test_build_index_count(kb, lectures):
    assert kb.build_index(lectures) == 3


def test_build_index_short_circuit(kb, lectures):
    kb.build_index(lectures)
    (lectures / "c.md").write_text("# 新\n新內容", encoding="utf-8")
    assert kb.build_index(lectures) == 3
    assert kb.build_index(lectures, rebuild=True) == 4
    assert len(kb.search("新內容", k=10)) == 4


def test_rebuild_does_not_duplicate(kb, lectures):
    kb.build_index(lectures)
    assert kb.build_index(lectures, rebuild=True) == 3
    assert len(kb.search("貓咪", k=10)) == 3


def test_missing_dir_not_found(kb, tmp_path):
    with pytest.raises(NotFound):
        kb.build_index(tmp_path / "nope")


def test_search_empty_index(kb):
    assert kb.search("x") == []


def test_search_ordering_and_scores(kb, lectures):
    kb.build_index(lectures)
    res = kb.search("貓咪喜歡吃魚和雞肉罐頭", k=3)
    assert res[0].heading == "貓咪 › 飲食"
    assert res[0].file == "a.md"
    assert res[0].score == pytest.approx(1.0, abs=1e-3)
    scores = [c.score for c in res]
    assert scores == sorted(scores, reverse=True)
    assert all(s is not None for s in scores)
    assert len(kb.search("貓咪", k=2)) == 2


def test_persists_across_instances(tmp_path, lectures, fake_embedding):
    KnowledgeBase(tmp_path / "c", embedding_function=fake_embedding).build_index(lectures)
    kb2 = KnowledgeBase(tmp_path / "c", embedding_function=fake_embedding)
    assert kb2.build_index(lectures) == 3


def test_answer_found(kb, lectures):
    kb.build_index(lectures)
    llm = FakeLLM(["貓咪喜歡吃魚。"])
    ans = answer_question(kb, llm, "貓咪喜歡吃魚和雞肉罐頭", "SYS", k=3, min_score=0.5)
    assert ans.found and ans.text == "貓咪喜歡吃魚。"
    assert len(llm.calls) == 1
    msgs = llm.calls[0]["messages"]
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert "貓咪喜歡吃魚和雞肉罐頭" in msgs[1]["content"]
    assert "a.md › 貓咪 › 飲食" in ans.citations
    assert len(ans.citations) == len(set(ans.citations))


def test_citations_deduplicated(tmp_path, fake_embedding):
    d = tmp_path / "l"
    d.mkdir()
    (d / "x.md").write_text("# T\n" + "貓咪吃魚。" * 200, encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "c", embedding_function=fake_embedding)
    assert kb.build_index(d) > 1
    llm = FakeLLM(["ok"])
    ans = answer_question(kb, llm, "貓咪吃魚", "S", k=4, min_score=0.0)
    assert ans.citations == ["x.md › T"]
    assert len(llm.calls) == 1


def test_answer_not_found_no_llm_call(kb, lectures):
    kb.build_index(lectures)
    llm = FakeLLM()
    ans = answer_question(kb, llm, "zzzqqq", "S", min_score=0.99)
    assert (ans.found, ans.citations, ans.text) == (False, [], NOT_FOUND_TEXT)
    assert llm.calls == []


def test_answer_empty_index_not_found(kb):
    llm = FakeLLM()
    assert answer_question(kb, llm, "x", "S").found is False
    assert llm.calls == []
