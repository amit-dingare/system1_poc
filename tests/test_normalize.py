from decimal import Decimal as D

import pytest

from bench.normalize import (currency, identifier, money, normalize_discount, normalize_field,
                             parse_date, parse_number, quantity, text)


@pytest.mark.parametrize("raw, locale, expected", [
    ("1,234.56", "us", D("1234.56")),
    ("$1,234.56", "us", D("1234.56")),
    ("1.234,56", "eu", D("1234.56")),
    ("1.234,56 €", "eu", D("1234.56")),
    ("EUR 1.234,56", "eu", D("1234.56")),
    ("1 234,56", "eu", D("1234.56")),
    ("1\u00a0234,56", "eu", D("1234.56")),
    ("1'234.56", "us", D("1234.56")),
    ("1,234,567.89", "us", D("1234567.89")),
    ("1.234.567,89", "eu", D("1234567.89")),
    ("1.234.567", "eu", D("1234567")),
    ("1,234,567", "us", D("1234567")),
    ("12.5", "us", D("12.5")),
    ("12,5", "eu", D("12.5")),
    ("12,50", "us", D("12.50")),   # two decimals after a comma is a decimal comma in any locale
    ("0,750", "eu", D("0.750")),
    ("0.750", "us", D("0.750")),
    # ambiguous on their own: the document locale decides
    ("1.500", "us", D("1.500")),
    ("1.500", "eu", D("1500")),
    ("1,500", "us", D("1500")),
    ("1,500", "eu", D("1.500")),
    ("60.000", "id", D("60000")),
    ("60,000", "id", D("60000")),
    ("Rp60.000", "id", D("60000")),
    ("1.250.000", "id", D("1250000")),
    # negatives and credits
    ("-45.00", "us", D("-45.00")),
    ("(45.00)", "us", D("-45.00")),
    ("45.00-", "us", D("-45.00")),
    ("45.00 CR", "us", D("-45.00")),
    ("-$45.00", "us", D("-45.00")),
    ("$-45.00", "us", D("-45.00")),
    ("−45,00", "eu", D("-45.00")),
    # quantities
    ("2 x", "id", D("2")),
    ("1X", "id", D("1")),
    ("@28,000", "id", D("28000")),
    ("@ 4.50", "us", D("4.50")),
    ("x3", "us", D("3")),
    ("7", "us", D("7")),
    (3, "us", D("3")),
    (2.5, "us", D("2.5")),
    (D("9.10"), "us", D("9.10")),
])
def test_parse_number(raw, locale, expected):
    assert parse_number(raw, locale) == expected


@pytest.mark.parametrize("raw", [None, "", "  ", "-", "n/a", "abc", "12.34.5", "1,23,4", True, "1.2.3,4.5"])
def test_parse_number_rejects(raw):
    assert parse_number(raw) is None


def test_money_rounds_half_up_and_compares_by_value():
    assert money("10.005") == D("10.01")
    assert money("10") == D("10.00") == money("10.00")
    assert money(None) is None


def test_quantity_ignores_trailing_zeros():
    assert quantity("2.00") == quantity("2") == D(2)


def test_discount_is_compared_as_positive():
    assert normalize_discount("-12.00") == normalize_discount("12.00") == D("12.00")


@pytest.mark.parametrize("raw, locale, expected", [
    ("2026-03-04", "us", "2026-03-04"),
    ("2026/03/04", "eu", "2026-03-04"),
    ("2026-03-04T00:00:00", "us", "2026-03-04"),
    ("03/04/2026", "us", "2026-03-04"),
    ("03/04/2026", "uk", "2026-04-03"),
    ("04.03.2026", "us", "2026-03-04"),   # dotted dd.mm.yyyy is day-first everywhere
    ("04.03.2026", "eu", "2026-03-04"),
    ("13/04/2026", "us", "2026-04-13"),   # day > 12 resolves the order
    ("04/13/2026", "uk", "2026-04-13"),
    ("4/3/26", "us", "2026-04-03"),
    ("March 4, 2026", "us", "2026-03-04"),
    ("Mar 4 2026", "us", "2026-03-04"),
    ("4 March 2026", "uk", "2026-03-04"),
    ("4th March 2026", "uk", "2026-03-04"),
    ("04-Mar-2026", "us", "2026-03-04"),
    ("4. März 2026", "eu", "2026-03-04"),
    ("Sept 30, 2026", "us", "2026-09-30"),
])
def test_parse_date(raw, locale, expected):
    assert parse_date(raw, locale) == expected


def test_parse_date_native_and_invalid():
    import datetime as dt
    assert parse_date(dt.date(2026, 1, 2)) == "2026-01-02"
    assert parse_date(dt.datetime(2026, 1, 2, 5, 6)) == "2026-01-02"
    assert parse_date("31/02/2026", "uk") is None
    assert parse_date("next tuesday") is None
    assert parse_date(None) is None


@pytest.mark.parametrize("raw, expected", [
    ("$", "USD"), ("usd", "USD"), ("US Dollars", "USD"), ("€", "EUR"), ("Euro", "EUR"),
    ("£", "GBP"), ("GBP", "GBP"), ("Rp", "IDR"), ("chf", "CHF"), ("JPY", "JPY"),
    ("", None), ("money", None),
])
def test_currency(raw, expected):
    assert currency(raw) == expected


def test_text_and_identifier():
    assert text("  ACME   Supply, Inc. ") == text("acme supply inc") == "acme supply inc"
    assert text("Café") == "café"
    assert identifier("INV-00123") == identifier("inv-00123") == "INV-00123"
    assert identifier("# INV 00123") == "INV00123"
    assert identifier("No. 4471") == "4471"
    assert identifier("PO-77") != identifier("PO-78")
    assert identifier("") is None


def test_normalize_field_dispatch():
    assert normalize_field("total", "1.234,50", "eu") == D("1234.50")
    assert normalize_field("invoice_date", "03/04/2026", "uk") == "2026-04-03"
    assert normalize_field("currency", "€") == "EUR"
    assert normalize_field("po_number", " po-1 ") == "PO-1"
    assert normalize_field("vendor_name", "Acme, LLC") == "acme llc"
    assert normalize_field("quantity", "3.0") == D(3)


def test_parenthesized_currency_note_is_ignored():
    assert parse_number("$41,747.50 (USD)", "us") == D("41747.50")
    assert parse_number("1.234,50 (EUR)", "eu") == D("1234.50")
    assert parse_number("(1,200.00)", "us") == D("-1200.00")
    assert parse_number("(USD)", "us") is None


def test_spaces_only_as_thousands_separators():
    assert parse_number("1 234 567,50", "eu") == D("1234567.50")
    assert parse_number("12 500", "us") == D("12500")
    assert parse_number("3822 7007 7007 2548", "us") is None
    assert money("1" * 40, "us") is None
