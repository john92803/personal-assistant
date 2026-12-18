"""應用程式入口：整合路由與各功能模組，並提供 Gradio 介面。只有這個檔案 import gradio。"""
from __future__ import annotations

import argparse
from contextlib import closing

from . import config, db, einvoice, knowledge, ledger, persona, router, todo
from .errors import AssistantError, InvalidInput, NotFound, Unavailable
from .llm import GroqLLM


class Assistant:
    def __init__(self, settings, llm=None, kb=None) -> None:
        self.settings = settings
        self.llm = llm or GroqLLM(settings.groq_api_key, settings.chat_model)
        self._kb = kb
        db.init_db(settings.db_path)

    def knowledge_base(self):
        """延遲建立：載入嵌入模型很慢，第一次需要時才做。"""
        if self._kb is None:
            self._kb = knowledge.KnowledgeBase(self.settings.chroma_dir, self.settings.embedding_model)
        return self._kb

    def respond(self, text: str, image, history: list[dict]) -> str:
        text = (text or "").strip()
        try:
            return self._respond(text, image, history or [])
        except Unavailable as exc:
            return f"抱歉，助理暫時無法連線，請稍後再試。（{exc}）"
        except (InvalidInput, NotFound) as exc:
            return str(exc)

    def _respond(self, text: str, image, history: list[dict]) -> str:
        llm = self.llm
        now = config.now()
        with closing(db.connect(self.settings.db_path)) as conn:
            if image is not None:
                payloads = einvoice.decode_qr_image(image)
                expenses = ledger.record_from_invoice(conn, llm, payloads)
                facts = [f for e in expenses for f in (e.item, str(e.amount))]
                draft = persona.format_expenses_added(expenses)
                return persona.polish(llm, text or "上傳發票", draft, facts)
            if not text:
                return "請輸入想詢問或記錄的內容，或上傳發票圖片。"
            result = router.route(llm, text, history, now.date())
            f = result.fields
            if result.intent == "qa":
                ans = knowledge.answer_question(self.knowledge_base(), llm, f.query, persona.SYSTEM_PROMPT)
                if ans.found and ans.citations:
                    return f"{ans.text}\n\n📚 出處：" + "、".join(ans.citations)
                return ans.text
            if result.intent == "todo_add":
                t = todo.add_todo(conn, f.title, f.due_at, now.replace(tzinfo=None))
                return persona.polish(llm, text, persona.format_todo_added(t), [t.title])
            if result.intent == "todo_query":
                return persona.format_todo_list(todo.list_todos(conn, f.start, f.end), f.start, f.end)
            if result.intent == "expense_add":
                entries = [(x.item, x.amount, x.spent_at) for x in f.expenses]
                added = ledger.add_expenses(conn, llm, entries, [x.category for x in f.expenses])
                facts = [v for e in added for v in (e.item, str(e.amount))]
                return persona.polish(llm, text, persona.format_expenses_added(added), facts)
            if result.intent == "expense_query":
                summary = ledger.query_expenses(conn, f.start, f.end, f.category, f.keyword)
                return persona.format_expense_summary(summary)
            return persona.chat(llm, text, history)


def build_ui(assistant: Assistant):
    import gradio as gr

    def handle(text, image, history):
        history = list(history or [])
        reply = assistant.respond(text, image, history)
        shown = (text or "").strip() or ("🧾 上傳發票" if image is not None else "")
        history += [{"role": "user", "content": shown}, {"role": "assistant", "content": reply}]
        return history, "", None

    with gr.Blocks(title="個人助理") as demo:
        gr.Markdown("# 個人助理\n講義問答、待辦事項、記帳，一個視窗搞定。可輸入文字，或上傳電子發票照片。")
        chatbot = gr.Chatbot(height=450)
        box = gr.Textbox(placeholder="例如：下週五前交報告、午餐 120", show_label=False)
        image = gr.Image(type="numpy", label="上傳發票（選填）")
        send = gr.Button("送出", variant="primary")
        for trigger in (send.click, box.submit):
            trigger(handle, [box, image, chatbot], [chatbot, box, image])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="個人助理")
    parser.add_argument("--share", action="store_true", help="建立 Gradio 公開連結")
    parser.add_argument("--data-dir", default=None, help="資料夾（預設 PA_DATA_DIR 或 ./data）")
    parser.add_argument("--build-index", action="store_true", help="啟動前建立講義索引")
    args = parser.parse_args()
    settings = config.load_settings(data_dir=args.data_dir)
    assistant = Assistant(settings)
    if args.build_index:
        n = assistant.knowledge_base().build_index(settings.lectures_dir)
        print(f"講義索引完成，共 {n} 段")
    build_ui(assistant).launch(share=args.share)


if __name__ == "__main__":
    main()
