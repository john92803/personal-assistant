"""以真實 Groq 評估意圖路由器的準確率（需要 GROQ_API_KEY）。

用法：python scripts/eval_router.py
準確率低於 90% 時以非零狀態結束。此檔不會被 pytest 收集。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant import config, router  # noqa: E402
from assistant.errors import AssistantError  # noqa: E402
from assistant.llm import GroqLLM  # noqa: E402

THRESHOLD = 0.9
CASES_PATH = ROOT / "tests" / "router_cases.json"


def main() -> int:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    settings = config.load_settings()
    llm = GroqLLM(settings.groq_api_key, settings.chat_model)
    today = config.today()
    correct = 0
    for case in cases:
        try:
            result = router.route(llm, case["text"], [], today)
            got, fields = result.intent, result.fields.model_dump(mode="json")
        except AssistantError as exc:
            got, fields = f"ERROR({exc})", {}
        ok = got == case["intent"]
        correct += ok
        print(f"[{'OK' if ok else 'XX'}] {case['text']}  期望={case['intent']}  實際={got}  {fields}")
    accuracy = correct / len(cases)
    print(f"\n準確率：{correct}/{len(cases)} = {accuracy:.1%}（門檻 {THRESHOLD:.0%}）")
    return 0 if accuracy >= THRESHOLD else 1


if __name__ == "__main__":
    sys.exit(main())
