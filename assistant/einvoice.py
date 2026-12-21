"""台灣電子發票 QR Code 解析與影像解碼。

格式依財政部規格憑記憶實作，尚未對照官方文件驗證。
"""
from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from datetime import date

from .errors import InvalidInput

_INVOICE_NO = re.compile(r"[A-Za-z]{2}\d{8}")
_HEADER_LEN = 77
_NO_QR = "讀不到發票 QR，請換一張清晰的照片，或直接輸入品項與金額"


@dataclass
class InvoiceItem:
    name: str
    quantity: float
    unit_price: float


@dataclass
class Invoice:
    invoice_no: str
    date: date
    total: int
    items: list[InvoiceItem]


def _decode_name(name: str, flag: str) -> str:
    """編碼旗標為 2 時品名是 Base64；解不出來就保留原字串。"""
    if flag != "2":
        return name
    try:
        return base64.b64decode(name, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return name


def _parse_header(left: str) -> tuple[str, date, int]:
    if len(left) < _HEADER_LEN:
        raise InvalidInput("發票 QR Code 內容長度不足，請確認拍到的是發票左側的 QR Code")
    invoice_no = left[:10]
    if not _INVOICE_NO.fullmatch(invoice_no):
        raise InvalidInput("發票號碼格式不正確，請確認拍到的是發票左側的 QR Code")
    ymd = left[10:17]
    try:
        inv_date = date(int(ymd[:3]) + 1911, int(ymd[3:5]), int(ymd[5:7]))
    except ValueError as exc:
        raise InvalidInput("發票日期不正確，無法解析這張發票") from exc
    try:
        total = int(left[29:37], 16)
    except ValueError as exc:
        raise InvalidInput("發票總金額格式不正確，無法解析這張發票") from exc
    return invoice_no.upper(), inv_date, total


def _triples(tokens: list[str], flag: str) -> list[InvoiceItem]:
    items: list[InvoiceItem] = []
    for i in range(0, len(tokens) - len(tokens) % 3, 3):
        name, qty, price = (t.strip() for t in tokens[i : i + 3])
        try:
            quantity, unit_price = float(qty), float(price)
        except ValueError:
            continue
        name = _decode_name(name, flag)
        if name:
            items.append(InvoiceItem(name, quantity, unit_price))
    return items


def parse_invoice_qr(left: str, right: str | None = None) -> Invoice:
    """解析左側（與選用的右側）QR 內容。格式錯誤丟 InvalidInput。"""
    left = left.strip()
    invoice_no, inv_date, total = _parse_header(left)
    parts = left[_HEADER_LEN:].split(":")[1:]  # 去掉標頭後的空字串
    # parts: 營業人自用區、本 QR 品項數、總品項數、編碼旗標、品名/數量/單價...
    flag = parts[3].strip() if len(parts) > 3 else "0"
    tokens = parts[4:]
    if right:
        extra = right.strip()
        if extra.startswith("**"):
            extra = extra[2:]
        tokens += extra.lstrip(":").split(":") if extra else []
    return Invoice(invoice_no, inv_date, total, _triples(tokens, flag))


def split_left_right(payloads: list[str]) -> tuple[str, str | None]:
    """從多個 QR 字串找出左側與右側（右側以 `**` 開頭）。"""
    right = next((p for p in payloads if p.startswith("**")), None)
    left = next((p for p in payloads if _INVOICE_NO.fullmatch(p[:10])), None)
    if left is None:
        raise InvalidInput("讀不到發票左側的 QR Code，請拍清楚整張發票")
    return left, right


def decode_qr_image(image) -> list[str]:
    """numpy 影像（RGB 或灰階）→ QR 字串清單；讀不到丟 InvalidInput。

    先用 zxing-cpp（手機拍的發票也讀得到），沒安裝或讀不到時才退回 OpenCV。
    """
    if image is None:
        raise InvalidInput(_NO_QR)
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    found: list[str] = []
    for scan in (_scan_zxing, _scan_opencv):
        for text in scan(arr):
            if text and text not in found:
                found.append(text)
        if any(not t.startswith("**") for t in found):  # 已讀到左側 QR
            break
    if not found:
        raise InvalidInput(_NO_QR)
    return found


def _scan_zxing(arr) -> list[str]:
    try:
        import zxingcpp
    except ImportError:
        return []
    results = zxingcpp.read_barcodes(arr, formats=zxingcpp.BarcodeFormat.QRCode)
    return [r.text for r in results]


def _scan_opencv(arr) -> list[str]:
    import cv2

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
        detector = cv2.wechat_qrcode_WeChatQRCode()
        scan = lambda img: list(detector.detectAndDecode(img)[0])  # noqa: E731
    else:
        qr = cv2.QRCodeDetector()
        scan = lambda img: list(qr.detectAndDecodeMulti(img)[1] or [])  # noqa: E731
    found: list[str] = []
    for candidate in (arr, gray, big):
        for text in scan(candidate):
            if text and text not in found:
                found.append(text)
        if any(not t.startswith("**") for t in found):
            break
    return found
