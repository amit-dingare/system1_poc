"""Normalizers used by every scorer. A bug here invalidates every result, so each rule is tested.

Every function returns a canonical value, or None when the input is empty or unparseable.
Numbers become Decimal, dates become ISO strings, currencies become ISO 4217 codes.

`locale` is a property of the document, not of the model: "us" (1,234.56, mm/dd), "eu"
(1.234,56, dd.mm), "uk" (1,234.56, dd/mm) or "id" (Indonesian receipts: 60.000 = 60000).
It is used only to resolve formats that are ambiguous on their own, such as 1.500 or 03/04.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

_CURRENCY_CHARS = "$€£¥₹₩"
_SPACES = "\u00a0\u202f\u2009 '’"  # space-like thousands separators, incl. Swiss apostrophe


def is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() in {"", "-", "—", "n/a", "N/A", "null", "None"})


def parse_number(value: Any, locale: str = "us") -> Decimal | None:
    """Parse an amount or quantity printed in US, European or Indonesian style."""
    if is_blank(value) or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    s = unicodedata.normalize("NFKC", str(value)).strip()
    # A parenthesized note without digits, such as "(USD)" in "$41,747.50 (USD)", is not part of
    # the number; parentheses around digits still mean a negative amount.
    s = re.sub(r"\s*\([^()0-9]*\)", "", s).strip()
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    s = re.sub(r"(?i)(?<![a-z])(usd|eur|gbp|idr|rp|chf|cad|aud)(?![a-z])\.?", "", s)
    s = s.replace("−", "-").replace("–", "-").replace("@", "")
    for c in _CURRENCY_CHARS:
        s = s.replace(c, "")
    s = s.strip()
    if re.search(r"(?i)\bcr$", s):
        negative, s = True, re.sub(r"(?i)\s*\bcr$", "", s)
    s = s.strip()
    if s.endswith("-"):
        negative, s = True, s[:-1].strip()
    if s.startswith("-"):
        negative, s = True, s[1:].strip()
    # x-suffixed quantities such as "2 x" or "x2"
    s = re.sub(r"(?i)^x\s*|\s*x$", "", s).strip()
    for c in _SPACES:
        s = s.replace(c, " ")
    if " " in s.strip():
        # spaces are accepted only as thousands separators between 3-digit groups ("1 234 567,50");
        # anything else ("3822 7007 2548") is several numbers, not one
        if not re.fullmatch(r"\d{1,3}( \d{3})+([.,]\d+)?", s.strip()):
            return None
    s = s.replace(" ", "")
    if not s or not re.fullmatch(r"[0-9.,]+", s) or not re.search(r"\d", s):
        return None
    dots, commas = s.count("."), s.count(",")
    if dots and commas:
        decimal_sep = "." if s.rfind(".") > s.rfind(",") else ","
        thousands = "," if decimal_sep == "." else "."
        s = s.replace(thousands, "").replace(decimal_sep, ".")
    elif dots or commas:
        sep = "." if dots else ","
        count = dots or commas
        head, _, tail = s.rpartition(sep)
        if count > 1:
            if not all(len(g) == 3 for g in s.split(sep)[1:]):
                return None
            s = s.replace(sep, "")
        elif len(tail) == 3 and head and len(head) <= 3 and head != "0":
            # 1.500 / 1,500 is ambiguous on its own; the document's locale decides.
            decimal_here = (sep == "," and locale == "eu") or (sep == "." and locale in {"us", "uk"})
            s = s.replace(sep, ".") if decimal_here else s.replace(sep, "")
        else:
            s = s.replace(sep, ".")
    try:
        number = Decimal(s)
    except InvalidOperation:
        return None
    return -number if negative else number


def money(value: Any, locale: str = "us") -> Decimal | None:
    number = parse_number(value, locale)
    if number is None:
        return None
    try:
        return number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation:  # too many digits to be an amount
        return None


def quantity(value: Any, locale: str = "us") -> Decimal | None:
    return parse_number(value, locale)  # Decimal equality ignores trailing zeros: 2.00 == 2


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MONTHS.update({"sept": 9, "mär": 3, "mrz": 3, "mai": 5, "okt": 10, "dez": 12, "janv": 1,
                "févr": 2, "avr": 4, "juin": 6, "juil": 7, "août": 8, "déc": 12})


def parse_date(value: Any, locale: str = "us") -> str | None:
    """Return an ISO date. Day-month order for numeric dates follows the locale."""
    if is_blank(value):
        return None
    if isinstance(value, dt.datetime):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    s = unicodedata.normalize("NFKC", str(value)).strip().lower()
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s).replace(",", " ")
    s = re.sub(r"\s+", " ", s)

    def make(y: int, m: int, d: int) -> str | None:
        if y < 100:
            y += 2000
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            return None

    if m := re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[t ].*)?", s):
        return make(int(m[1]), int(m[2]), int(m[3]))
    if m := re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", s):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        day_first = locale in {"eu", "uk", "id"} or m[0].count(".") == 2
        if a > 12:
            day_first = True
        elif b > 12:
            day_first = False
        return make(y, b, a) if day_first else make(y, a, b)
    words = re.sub(r"[.\-/]", " ", s).split()
    if len(words) == 3:
        def month_of(w: str) -> int | None:
            for key, number in _MONTHS.items():
                if w.startswith(key) and (len(key) >= 3):
                    return number
            return None
        if words[0].isdigit() and month_of(words[1]) and words[2].isdigit():
            return make(int(words[2]), month_of(words[1]), int(words[0]))
        if month_of(words[0]) and words[1].isdigit() and words[2].isdigit():
            return make(int(words[2]), month_of(words[0]), int(words[1]))
    return None


_CURRENCY_MAP = {
    "$": "USD", "us$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD", "us dollars": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP", "pounds sterling": "GBP",
    "rp": "IDR", "idr": "IDR", "rupiah": "IDR",
    "chf": "CHF", "cad": "CAD", "c$": "CAD", "aud": "AUD", "a$": "AUD",
}


def currency(value: Any) -> str | None:
    if is_blank(value):
        return None
    s = unicodedata.normalize("NFKC", str(value)).strip().lower().rstrip(".")
    if s in _CURRENCY_MAP:
        return _CURRENCY_MAP[s]
    if re.fullmatch(r"[a-z]{3}", s):
        return s.upper()
    return None


def text(value: Any) -> str | None:
    """Case-, accent-width-, punctuation- and whitespace-insensitive text."""
    if is_blank(value):
        return None
    s = unicodedata.normalize("NFKC", str(value)).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def identifier(value: Any) -> str | None:
    """Invoice and PO numbers: drop whitespace, a leading '#' or 'No.', and case."""
    if is_blank(value):
        return None
    s = unicodedata.normalize("NFKC", str(value)).strip()
    s = re.sub(r"(?i)^(no\.?|nr\.?|number|#)\s*[:#]?\s*", "", s)
    s = re.sub(r"\s+", "", s).upper().strip(".:,;")
    return s or None


FIELD_KIND = {
    "invoice_number": "id", "po_number": "id",
    "invoice_date": "date", "due_date": "date",
    "vendor_name": "text", "currency": "currency",
    "subtotal": "money", "tax": "money", "discount": "money", "total": "money",
    "description": "text", "quantity": "quantity", "unit_price": "money", "line_amount": "money",
}


def normalize_field(name: str, value: Any, locale: str = "us") -> Any:
    kind = FIELD_KIND[name]
    if kind == "id":
        return identifier(value)
    if kind == "date":
        return parse_date(value, locale)
    if kind == "currency":
        return currency(value)
    if kind == "money":
        return money(value, locale)
    if kind == "quantity":
        return quantity(value, locale)
    return text(value)


def normalize_discount(value: Any, locale: str = "us") -> Decimal | None:
    """Discounts are compared as positive amounts: '-10.00' and '10.00' are the same discount."""
    amount = money(value, locale)
    return None if amount is None else abs(amount)
