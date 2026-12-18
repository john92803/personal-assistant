"""全專案共用的錯誤分類。由 app.py 統一轉成給使用者看的訊息。"""


class AssistantError(Exception):
    """所有可預期錯誤的基底類別。訊息應可直接顯示給使用者。"""


class InvalidInput(AssistantError):
    """輸入格式或內容不合法，例如金額 <= 0、QR 內容無法解析。"""


class NotFound(AssistantError):
    """找不到指定資料。"""


class Unavailable(AssistantError):
    """外部服務（Groq）逾時、連線失敗或回傳無法使用的內容。"""
