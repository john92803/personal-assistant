import base64
from datetime import date

import numpy as np
import pytest

from assistant.einvoice import InvoiceItem, decode_qr_image, parse_invoice_qr, split_left_right
from assistant.errors import InvalidInput


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def make_header(invoice_no="AB12345678", roc="1151218", total=111):
    h = f"{invoice_no}{roc}0123{0:08X}{total:08X}{'00000000'}{'12345678'}{'A' * 24}"
    assert len(h) == 77 or roc is None, len(h)
    return h


def make_left(items=(), total=111, invoice_no="AB12345678", roc="1151218", n_in_qr=None,
              total_items=None, flag="0", encode=False):
    items = list(items)
    n_in_qr = len(items) if n_in_qr is None else n_in_qr
    total_items = len(items) if total_items is None else total_items
    s = make_header(invoice_no, roc, total) + f":**********:{n_in_qr}:{total_items}:{flag}"
    for name, q, p in items:
        if encode:
            name = base64.b64encode(name.encode()).decode()
        s += f":{name}:{_fmt(q)}:{_fmt(p)}"
    return s


def make_right(items, flag=None):
    s = "**"
    for name, q, p in items:
        s += f":{name}:{_fmt(q)}:{_fmt(p)}"
    return s


def test_header_parsing():
    inv = parse_invoice_qr(make_left(total=1240))
    assert inv.invoice_no == "AB12345678"
    assert inv.date == date(2026, 12, 18)
    assert inv.total == 1240
    assert inv.items == []


def test_header_lowercase_invoice_no_uppercased():
    assert parse_invoice_qr(make_left(invoice_no="ab12345678")).invoice_no == "AB12345678"


def test_roc_date_conversion():
    assert parse_invoice_qr(make_left(roc="1130229")).date == date(2024, 2, 29)


def test_items_from_left():
    inv = parse_invoice_qr(make_left(items=[("牛奶", 2, 35), ("麵包", 1, 40.5)]))
    assert inv.items == [InvoiceItem("牛奶", 2.0, 35.0), InvoiceItem("麵包", 1.0, 40.5)]


def test_items_from_left_and_right():
    left = make_left(items=[("A", 1, 10)], total_items=2)
    right = make_right([("B", 3, 5)])
    inv = parse_invoice_qr(left, right)
    assert [(i.name, i.quantity, i.unit_price) for i in inv.items] == [("A", 1, 10), ("B", 3, 5)]


def test_right_only_marker_adds_nothing():
    assert parse_invoice_qr(make_left(), "**").items == []


def test_base64_names_with_flag_2():
    left = make_left(items=[("牛奶", 1, 35)], flag="2", encode=True)
    right = make_right([(base64.b64encode("麵包".encode()).decode(), 1, 40)])
    inv = parse_invoice_qr(left, right)
    assert [i.name for i in inv.items] == ["牛奶", "麵包"]


def test_invalid_base64_name_kept_raw():
    inv = parse_invoice_qr(make_left(items=[("!!notb64", 1, 5)], flag="2"))
    assert inv.items[0].name == "!!notb64"


def test_flag_0_names_not_decoded():
    name = base64.b64encode(b"abcd").decode()
    inv = parse_invoice_qr(make_left(items=[(name, 1, 5)], flag="0"))
    assert inv.items[0].name == name


def test_incomplete_trailing_triple_dropped():
    s = make_left(items=[("A", 1, 10)]) + ":B:2"
    inv = parse_invoice_qr(s)
    assert [i.name for i in inv.items] == ["A"]


def test_non_numeric_triple_skipped():
    s = make_left(items=[("A", 1, 10)]) + ":B:x:y:C:1:2"
    assert [i.name for i in parse_invoice_qr(s).items] == ["A", "C"]


@pytest.mark.parametrize("bad", [
    "",
    "short",
    "AB1234567" + "0" * 80,                     # 發票號碼太短/格式錯
    "1234567890" + "1151218" + "0" * 60,         # 號碼非 2 英文 + 8 數字
    make_left(roc="1151318"),                   # 月份 13
    make_left(roc="1150230"),                   # 2/30
    make_left(roc="abcdefg"),                   # 非數字日期
])
def test_malformed_header_raises(bad):
    with pytest.raises(InvalidInput):
        parse_invoice_qr(bad)


def test_bad_total_hex_raises():
    s = make_left()
    s = s[:29] + "ZZZZZZZZ" + s[37:]
    with pytest.raises(InvalidInput):
        parse_invoice_qr(s)


def test_split_left_right():
    left = make_left(items=[("A", 1, 1)])
    right = make_right([("B", 1, 1)])
    assert split_left_right([right, left]) == (left, right)
    assert split_left_right([left]) == (left, None)


def test_split_without_left_raises():
    with pytest.raises(InvalidInput):
        split_left_right(["**:B:1:1"])
    with pytest.raises(InvalidInput):
        split_left_right([])


def test_decode_none_raises():
    with pytest.raises(InvalidInput):
        decode_qr_image(None)


def test_decode_blank_image_raises():
    with pytest.raises(InvalidInput):
        decode_qr_image(np.full((200, 200, 3), 255, dtype=np.uint8))
    with pytest.raises(InvalidInput):
        decode_qr_image(np.full((200, 200), 255, dtype=np.uint8))


def test_decode_real_qr_roundtrip():
    qrcode = pytest.importorskip("qrcode")
    left = make_left(items=[("牛奶", 2, 35)], total=70)
    img = qrcode.make(left).convert("RGB")
    arr = np.asarray(img.resize((img.width * 2, img.height * 2)))
    payloads = decode_qr_image(arr)
    assert left in payloads
    inv = parse_invoice_qr(*split_left_right(payloads))
    assert inv.invoice_no == "AB12345678" and inv.total == 70


def test_decode_photo_like_left_and_right():
    """手機拍照的情況：兩個 QR 並排、模糊、略微旋轉、有雜訊。"""
    qrcode = pytest.importorskip("qrcode")
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("zxingcpp")
    left = make_left(items=[("雞腿排肉切片", 1, 89), ("大漢嫩豆腐", 1, 14)], total=103)
    right = "**" + " " * 100

    def render(text):
        img = qrcode.make(text, box_size=4, border=4).convert("L")
        return cv2.resize(np.asarray(img), (260, 260), interpolation=cv2.INTER_AREA)

    # 這組參數下 OpenCV 內建偵測器兩個 QR 都讀不到（與實際發票照片的情況相同）
    page = np.full((520, 900), 235, dtype=np.uint8)
    page[130:390, 60:320] = render(left)
    page[130:390, 480:740] = render(right)
    rot = cv2.getRotationMatrix2D((450, 260), 4, 1.0)
    page = cv2.warpAffine(page, rot, (900, 520), borderValue=235)
    page = cv2.GaussianBlur(page, (0, 0), 2.4)
    noise = np.random.default_rng(0).normal(0, 12, page.shape)
    page = np.clip(page + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([page] * 3, axis=-1)

    payloads = decode_qr_image(rgb)
    got_left, got_right = split_left_right(payloads)
    assert got_left == left and got_right is not None
    inv = parse_invoice_qr(got_left, got_right)
    assert [i.name for i in inv.items] == ["雞腿排肉切片", "大漢嫩豆腐"] and inv.total == 103
