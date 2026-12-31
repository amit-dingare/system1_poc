"""Seeded synthetic invoices with ground truth recorded at generation time.

Each invoice is a spec (vendor, dates, lines, amounts as printed) plus a deterministic text render
in one of six layouts. Ground truth is the value *printed* on the document; the claim label says
which error, if any, was planted:

- arithmetic_error: a printed line amount is not quantity x unit price (the subtotal sums the
  printed lines, so the total is overstated), or the printed subtotal is not the sum of the lines;
- missed_discount: the terms state an agreed discount that the invoice does not apply;
- duplicate_billing: the same line (description, quantity, price) is billed twice;
- no_issue.

Traps included on purpose: missing PO numbers, due dates and discounts; a printed tax *rate*
that could be read as a discount; wrapped multi-line descriptions; credit lines; 1-25 rows;
US (1,234.56; mm/dd), UK (1,234.56; dd/mm) and European (1.234,56; dd.mm) formats.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import random
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from .config import DATA, SEED

CENT = Decimal("0.01")
LAYOUTS = ["classic_us", "eu_formal", "keyvalue", "pipe_table", "uk_vat", "narrative"]
CLAIMS = ["no_issue", "arithmetic_error", "missed_discount", "duplicate_billing"]

# name, locale, layout, invoice-number pattern
VENDORS = [
    ("Northwind Office Supply", "us", "classic_us", "INV-{y}-{n:05d}"),
    ("Blue Ridge Industrial Parts", "us", "pipe_table", "BR{n:06d}"),
    ("Cascade Janitorial Services LLC", "us", "keyvalue", "CJS-{n:04d}"),
    ("Prairie Freight & Logistics", "us", "narrative", "PFL{y}{n:04d}"),
    ("Summit IT Solutions Inc.", "us", "classic_us", "S-{n:05d}"),
    ("Harbor Electrical Supply Co.", "us", "pipe_table", "{n:07d}"),
    ("Lone Star Packaging", "us", "keyvalue", "LSP/{y}/{n:04d}"),
    ("Great Lakes Lab Equipment", "us", "classic_us", "GL-{n:06d}"),
    ("Redwood Catering Group", "us", "narrative", "RCG-{n:04d}"),
    ("Mesa Facilities Maintenance", "us", "pipe_table", "MFM{n:05d}"),
    ("Atlantic Print & Signage", "us", "classic_us", "AP{n:05d}-A"),
    ("Pioneer Safety Products", "us", "keyvalue", "PSP-{y}-{n:03d}"),
    ("Rheinland Maschinenbau GmbH", "eu", "eu_formal", "RE-{y}-{n:05d}"),
    ("Lumière Fournitures SARL", "eu", "eu_formal", "F{y}{n:05d}"),
    ("Van der Berg Logistiek B.V.", "eu", "pipe_table", "VDB{n:06d}"),
    ("Nordisk Kontor A/S", "eu", "keyvalue", "NK-{n:05d}"),
    ("Iberia Componentes S.L.", "eu", "eu_formal", "IC/{y}/{n:04d}"),
    ("Alpen Elektro AG", "eu", "classic_us", "AE{n:06d}"),
    ("Thames Office Interiors Ltd", "uk", "uk_vat", "TOI-{n:05d}"),
    ("Pennine Fasteners Ltd", "uk", "uk_vat", "PF{n:06d}"),
    ("Clyde Marine Supplies", "uk", "keyvalue", "CMS-{y}-{n:04d}"),
    ("Severn Cleaning Contractors", "uk", "narrative", "SCC{n:05d}"),
    ("Cotswold Stationers", "uk", "uk_vat", "CS-{n:05d}"),
    ("Kent Data Services Ltd", "uk", "pipe_table", "KDS{n:05d}"),
]
CURRENCY = {"us": "USD", "eu": "EUR", "uk": "GBP"}
SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£"}
TAX_RATES = {"us": ["6.25", "7.0", "7.5", "8.25", "8.875"], "eu": ["19", "20", "21"], "uk": ["20"]}

ITEMS = [
    ("Copy paper A4 80gsm, 5 ream box", "18.40"), ("Black toner cartridge TN-2420", "64.99"),
    ("Ballpoint pens, blue, box of 50", "11.25"), ("Hanging file folders, letter, 25 pk", "21.80"),
    ("Hex bolt M10 x 60 zinc plated, box of 100", "32.10"), ("Hydraulic hose assembly 1/2 in x 36 in", "47.35"),
    ("Nitrile gloves, size L, case of 1000", "89.00"), ("Safety glasses, clear anti-fog", "6.75"),
    ("Janitorial service, monthly, Building C", "1450.00"), ("Floor stripping and waxing", "620.00"),
    ("Pallet freight, Dallas to Memphis", "780.00"), ("Fuel surcharge", "64.20"),
    ("On-site support, senior engineer (hours)", "145.00"), ("Laptop docking station USB-C", "189.00"),
    ("Microsoft 365 Business Standard licence, annual", "150.00"), ("Cat6 patch cable 3 m", "4.90"),
    ("Corrugated shipping box 18x12x12, bundle of 25", "27.50"), ("Stretch wrap 18 in x 1500 ft", "19.95"),
    ("Catering, working lunch for 25 attendees", "487.50"), ("Coffee service, weekly", "95.00"),
    ("Vinyl banner 3 x 8 ft, full colour", "142.00"), ("Business cards, 500 per box", "38.00"),
    ("Pipette tips 200 ul, rack of 96", "14.60"), ("Centrifuge tubes 50 ml, sleeve of 25", "22.40"),
    ("LED panel light 600x600 40W", "58.00"), ("Circuit breaker 20A single pole", "12.85"),
    ("Preventive maintenance visit, HVAC units 1-4", "560.00"), ("Replacement air filter 20x25x1, case of 12", "74.40"),
    ("Hi-vis vest class 2, size XL", "9.80"), ("First aid kit refill, 50 person", "41.00"),
]
LONG_SUFFIXES = [
    "as per quotation Q-{q} dated {d}, delivered to loading dock 2",
    "including installation, configuration and on-site testing at the customer premises",
    "rush order, shipped by express courier, signature required on delivery",
    "price as agreed under framework contract, batch and lot numbers on delivery note",
]


def _money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def fmt_number(x: Decimal, locale: str, decimals: int = 2) -> str:
    q = Decimal(1).scaleb(-decimals) if decimals else Decimal(1)
    s = f"{abs(x.quantize(q, rounding=ROUND_HALF_UP)):,.{decimals}f}"
    if locale == "eu":
        s = s.replace(",", "§").replace(".", ",").replace("§", ".")
    return ("-" if x < 0 else "") + s


def fmt_qty(x: Decimal, locale: str) -> str:
    if x == x.to_integral_value():
        return str(int(x))
    return fmt_number(x, locale, 1 if (x * 10) == (x * 10).to_integral_value() else 2)


def fmt_date(d: dt.date, locale: str, style: int) -> str:
    if locale == "eu":
        return [d.strftime("%d.%m.%Y"), d.isoformat(), f"{d.day}. {d.strftime('%B')} {d.year}"][style % 3]
    if locale == "uk":
        return [d.strftime("%d/%m/%Y"), f"{d.day} {d.strftime('%B')} {d.year}", d.strftime("%d-%b-%Y")][style % 3]
    return [d.strftime("%m/%d/%Y"), d.strftime("%B %d, %Y").replace(" 0", " "), d.isoformat()][style % 3]


def make_spec(rng: random.Random, index: int, claim: str, vendor_counts: dict[str, int],
              vendor_name: str | None = None) -> dict[str, Any]:
    if vendor_name is not None:  # a further invoice from a known vendor (non-duplicate pairs)
        vendor, locale, layout, pattern = next(v for v in VENDORS if v[0] == vendor_name)
    else:
        vendor, locale, layout, pattern = VENDORS[index % len(VENDORS)] if index < len(VENDORS) else rng.choice(VENDORS)
    vendor_counts[vendor] = vendor_counts.get(vendor, 0) + 1
    cur = CURRENCY[locale]
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(0, 330))
    number = pattern.format(y=date.year, n=rng.randrange(100, 99999 if "05d" in pattern or "06d" in pattern or "07d" in pattern else 9999))
    has_due = rng.random() > 0.22
    has_po = rng.random() > 0.30
    tax_exempt = rng.random() < 0.08
    tax_rate = Decimal(rng.choice(TAX_RATES[locale]))
    has_discount = claim != "missed_discount" and rng.random() < 0.35
    n_rows = rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 22, 25])
    wrap = rng.random() < 0.35
    credit = rng.random() < 0.12 and n_rows >= 2
    n_rows = min(n_rows, 25 - int(credit) - int(claim == "duplicate_billing"))  # printed rows stay within 1-25
    items = rng.sample(ITEMS, k=min(n_rows, len(ITEMS)))
    while len(items) < n_rows:
        items.append(rng.choice(ITEMS))
    lines = []
    for k, (desc, price) in enumerate(items):
        unit = Decimal(price) * Decimal(rng.choice(["0.9", "1", "1", "1.05", "1.15"]))
        unit = _money(unit)
        qty = Decimal(rng.choice([1, 1, 2, 3, 4, 5, 6, 10, 12, 20, 24, 50]))
        if "hours" in desc or "service" in desc.lower():
            qty = Decimal(rng.choice(["1", "2.5", "4", "7.5", "8"]))
        if wrap and rng.random() < 0.5:
            desc = desc + ", " + rng.choice(LONG_SUFFIXES).format(q=rng.randrange(1000, 9999), d=fmt_date(date - dt.timedelta(days=20), locale, 0))
        lines.append({"description": desc, "quantity": qty, "unit_price": unit, "line_amount": _money(qty * unit)})
    if credit:
        returned = lines[0]
        lines.append({"description": "Credit: returned " + returned["description"].split(",")[0].lower(),
                      "quantity": -Decimal(1), "unit_price": returned["unit_price"], "line_amount": -returned["unit_price"]})
    notes = []
    if claim == "duplicate_billing":
        j = rng.randrange(len(lines)) if not credit else 0
        lines.insert(min(j + 1 + rng.randrange(0, 2), len(lines)), copy.deepcopy(lines[j]))
    if claim == "arithmetic_error" and rng.random() < 0.6:
        j = rng.randrange(len(lines))
        if lines[j]["line_amount"] > 0:
            wrong = lines[j]["line_amount"] + _money(lines[j]["unit_price"] * rng.choice([1, 2, 10]))
            lines[j] = dict(lines[j], line_amount=wrong)
        else:
            lines[0] = dict(lines[0], line_amount=lines[0]["line_amount"] + _money(lines[0]["unit_price"]))
        subtotal = sum((l["line_amount"] for l in lines), Decimal(0))
    elif claim == "arithmetic_error":
        subtotal = sum((l["line_amount"] for l in lines), Decimal(0))
        subtotal += _money(subtotal * Decimal(rng.choice(["0.1", "0.09", "0.01"]))) or Decimal("10.00")
    else:
        subtotal = sum((l["line_amount"] for l in lines), Decimal(0))
    discount_pct = Decimal(rng.choice(["2", "3", "5", "10"]))
    discount = _money(subtotal * discount_pct / 100) if has_discount else None
    if claim == "missed_discount":
        notes.append(rng.choice([
            f"Per supply agreement, a {discount_pct}% volume discount applies to all orders.",
            f"Contract pricing: {discount_pct}% loyalty discount on net amount.",
            f"Agreed rebate of {discount_pct}% applies to this order (agreement ref. SA-{rng.randrange(100, 999)}).",
        ]))
    if has_discount:
        notes.append(rng.choice(["", f"Discount of {discount_pct}% applied as agreed."]))
    base = subtotal - (discount or 0)
    tax = None if tax_exempt else _money(base * tax_rate / 100)
    total = base + (tax or 0)
    show_rate_in_header = (not tax_exempt) and rng.random() < 0.45
    if tax_exempt:
        notes.append("Tax exempt: resale certificate on file.")
    if rng.random() < 0.3:
        notes.append("Payment terms: " + rng.choice(["Net 30", "Net 45", "Due on receipt", "Net 60"]))
    due = date + dt.timedelta(days=rng.choice([14, 30, 45, 60])) if has_due else None
    return {
        "vendor_name": vendor, "locale": locale, "layout": layout, "currency": cur,
        "invoice_number": number, "invoice_date": date, "due_date": due,
        "po_number": f"{rng.choice(['PO', 'PO-', '4500', 'P'])}{rng.randrange(10000, 999999)}" if has_po else None,
        "lines": lines, "subtotal": subtotal, "discount": discount, "discount_pct": discount_pct if has_discount else None,
        "tax": tax, "tax_rate": None if tax_exempt else tax_rate, "total": total,
        "show_rate_in_header": show_rate_in_header, "notes": [n for n in notes if n],
        "claim": claim, "date_style": rng.randrange(3), "customer": rng.choice(
            ["Contoso Manufacturing", "Fabrikam Retail Group", "Tailspin Distribution", "Adventure Works Ltd"]),
    }


# ---------------------------------------------------------------------------------------- render

def _wrap(desc: str, width: int) -> list[str]:
    words, out, cur = desc.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return out + ([cur] if cur else [])


def render(spec: dict[str, Any]) -> str:
    loc, cur = spec["locale"], spec["currency"]
    sym = SYMBOL[cur]
    n = lambda x: fmt_number(x, loc)  # noqa: E731
    d = lambda x: fmt_date(x, loc, spec["date_style"])  # noqa: E731
    rate = spec["tax_rate"]
    rate_s = (fmt_number(rate, loc, 2).rstrip("0").rstrip(",.") if rate is not None else "")
    layout = spec["layout"]
    L: list[str] = []
    lines = spec["lines"]

    def totals(label_sub, label_disc, label_tax, label_total, prefix=""):
        out = [f"{label_sub:<28}{prefix}{n(spec['subtotal']):>14}"]
        if spec["discount"] is not None:
            out.append(f"{label_disc:<28}{prefix}{n(-spec['discount']):>14}")
        if spec["tax"] is not None:
            out.append(f"{label_tax.format(rate=rate_s):<28}{prefix}{n(spec['tax']):>14}")
        out.append(f"{label_total:<28}{prefix}{n(spec['total']):>14}")
        return out

    if layout in ("classic_us", "uk_vat", "eu_formal"):
        if layout == "eu_formal":
            L += [spec["vendor_name"], "Industriestrasse 12 · 50667 Köln · USt-IdNr. DE812345678", "",
                  f"To: {spec['customer']}", "", "INVOICE / RECHNUNG", "",
                  f"Invoice No.:      {spec['invoice_number']}", f"Invoice date:     {d(spec['invoice_date'])}"]
            if spec["due_date"]:
                L.append(f"Payment due:      {d(spec['due_date'])}")
            if spec["po_number"]:
                L.append(f"Your order ref.:  {spec['po_number']}")
            L.append(f"Currency:         {cur}")
        elif layout == "uk_vat":
            L += [spec["vendor_name"].upper(), "Unit 4, Riverside Park, Leeds LS1 4AP", "VAT Reg No. GB 284 1234 56", "",
                  "TAX INVOICE", "", f"Invoice number   {spec['invoice_number']}",
                  f"Tax point / date {d(spec['invoice_date'])}"]
            if spec["po_number"]:
                L.append(f"Customer PO      {spec['po_number']}")
            if spec["due_date"]:
                L.append(f"Due by           {d(spec['due_date'])}")
            L += [f"Invoice to: {spec['customer']}"]
        else:
            L += [f"{spec['vendor_name']:<44}INVOICE", "1200 Commerce Way, Suite 300", "Springfield, IL 62701", "",
                  f"Bill To: {spec['customer']:<35}Invoice #: {spec['invoice_number']}",
                  f"{'':<44}Date: {d(spec['invoice_date'])}"]
            if spec["due_date"]:
                L.append(f"{'':<44}Due Date: {d(spec['due_date'])}")
            if spec["po_number"]:
                L.append(f"{'':<44}P.O. Number: {spec['po_number']}")
        if spec["show_rate_in_header"]:
            L.append(("VAT rate: " if loc != "us" else "Tax rate: ") + rate_s + "%")
        L.append("")
        head = ["Pos", "Description", "Qty", "Unit price", "Total"] if layout == "eu_formal" else \
               ["", "Description", "Qty", "Unit Price", "Amount"]
        L.append(f"{head[0]:<4}{head[1]:<42}{head[2]:>7}{head[3]:>13}{head[4]:>14}")
        L.append("-" * 80)
        for i, line in enumerate(lines, 1):
            parts = _wrap(line["description"], 40)
            pos = str(i) if layout == "eu_formal" else ""
            L.append(f"{pos:<4}{parts[0]:<42}{fmt_qty(line['quantity'], loc):>7}{n(line['unit_price']):>13}{n(line['line_amount']):>14}")
            for extra in parts[1:]:
                L.append(f"{'':<4}{extra}")
        L.append("-" * 80)
        if layout == "eu_formal":
            L += totals("Net amount", f"Discount {fmt_qty(spec['discount_pct'] or Decimal(0), loc)}%", "VAT {rate}%", f"Total amount due {cur}")
        elif layout == "uk_vat":
            L += totals("Net total", "Less discount", "VAT @ {rate}%", "TOTAL DUE", prefix=sym)
        else:
            L += totals("Subtotal", "Discount", "Sales Tax ({rate}%)", "TOTAL", prefix=sym)
    elif layout == "keyvalue":
        L += [f"Supplier: {spec['vendor_name']}", f"Customer: {spec['customer']}", "Document: Invoice",
              f"Invoice ID: {spec['invoice_number']}", f"Issue date: {d(spec['invoice_date'])}"]
        L.append(f"Due date: {d(spec['due_date'])}" if spec["due_date"] else "Due date:")
        L.append(f"PO: {spec['po_number']}" if spec["po_number"] else "PO: none provided")
        L.append(f"Currency: {cur}")
        if spec["show_rate_in_header"]:
            L.append(f"Rate: {rate_s}%")
        L.append("")
        for i, line in enumerate(lines, 1):
            L.append(f"Item {i}: {line['description']}; qty {fmt_qty(line['quantity'], loc)} @ "
                     f"{n(line['unit_price'])} = {n(line['line_amount'])}")
        L.append("")
        L.append(f"Net: {n(spec['subtotal'])}")
        if spec["discount"] is not None:
            L.append(f"Discount: {n(spec['discount'])}")
        if spec["tax"] is not None:
            L.append(f"Tax {rate_s}%: {n(spec['tax'])}")
        L.append(f"Amount due: {n(spec['total'])} {cur}")
    elif layout == "pipe_table":
        L += [f"== {spec['vendor_name']} ==", f"Bill #{spec['invoice_number']}   Issued {d(spec['invoice_date'])}"]
        meta = []
        if spec["due_date"]:
            meta.append(f"Due {d(spec['due_date'])}")
        if spec["po_number"]:
            meta.append(f"Purchase Order {spec['po_number']}")
        if meta:
            L.append("   ".join(meta))
        L.append(f"Sold to: {spec['customer']}   (amounts in {cur})")
        if spec["show_rate_in_header"]:
            L.append(f"Applicable tax rate {rate_s}%")
        L.append("")
        L.append("| Item | Qty | Price | Line total |")
        L.append("|---|---:|---:|---:|")
        for line in lines:
            parts = _wrap(line["description"], 48)
            L.append(f"| {parts[0]} | {fmt_qty(line['quantity'], loc)} | {n(line['unit_price'])} | {n(line['line_amount'])} |")
            for extra in parts[1:]:
                L.append(f"| {extra} | | | |")
        L.append("")
        L.append(f"Sub-total {n(spec['subtotal'])}")
        if spec["discount"] is not None:
            L.append(f"Less discount ({fmt_qty(spec['discount_pct'], loc)}%) {n(spec['discount'])}")
        if spec["tax"] is not None:
            L.append(f"Tax @ {rate_s}% {n(spec['tax'])}")
        L.append(f"Balance due {sym}{n(spec['total'])}")
    else:  # narrative
        L += [f"From: billing@{spec['vendor_name'].split()[0].lower()}.example", f"To: accounts.payable@{spec['customer'].split()[0].lower()}.example",
              f"Subject: Invoice {spec['invoice_number']}", "", "Hello,", "",
              f"Please find below invoice {spec['invoice_number']} from {spec['vendor_name']}, dated {d(spec['invoice_date'])}."]
        if spec["po_number"]:
            L.append(f"It relates to your purchase order {spec['po_number']}.")
        if spec["show_rate_in_header"]:
            L.append(f"Tax has been charged at the standard rate of {rate_s}%.")
        L.append("")
        for line in lines:
            L.append(f"- {fmt_qty(line['quantity'], loc)} x {line['description']} at {sym}{n(line['unit_price'])} each: {sym}{n(line['line_amount'])}")
        L.append("")
        L.append(f"Subtotal {sym}{n(spec['subtotal'])}.")
        if spec["discount"] is not None:
            L.append(f"We have deducted a discount of {sym}{n(spec['discount'])}.")
        if spec["tax"] is not None:
            L.append(f"Tax comes to {sym}{n(spec['tax'])}.")
        L.append(f"The total amount payable is {sym}{n(spec['total'])} ({cur})" +
                 (f", due by {d(spec['due_date'])}." if spec["due_date"] else "."))
        L += ["", "Kind regards,", f"Accounts Receivable, {spec['vendor_name']}"]
    if spec["notes"]:
        L.append("")
        L += spec["notes"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------- dataset

def _plain(x: Any) -> Any:
    if isinstance(x, Decimal):
        return str(x)
    if isinstance(x, dt.date):
        return x.isoformat()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


def ground_truth(spec: dict[str, Any]) -> dict[str, Any]:
    gt = {k: spec[k] for k in ("invoice_number", "invoice_date", "due_date", "po_number", "vendor_name",
                               "currency", "subtotal", "tax", "discount", "total")}
    gt["line_items"] = [dict(l) for l in spec["lines"]]
    return _plain(gt)


def spec_from_json(spec: dict[str, Any]) -> dict[str, Any]:
    """Rebuild Decimal/date types from a stored spec so it can be re-rendered (duplicate pairs)."""
    s = copy.deepcopy(spec)
    for k in ("invoice_date", "due_date"):
        s[k] = dt.date.fromisoformat(s[k]) if s[k] else None
    for k in ("subtotal", "discount", "discount_pct", "tax", "tax_rate", "total"):
        s[k] = Decimal(s[k]) if s[k] is not None else None
    s["lines"] = [{**l, **{c: Decimal(l[c]) for c in ("quantity", "unit_price", "line_amount")}} for l in s["lines"]]
    return s


def generate(n: int = 200, seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    claims = (["no_issue"] * 120 + ["arithmetic_error"] * 30 + ["missed_discount"] * 25 + ["duplicate_billing"] * 25)
    claims = (claims * ((n // len(claims)) + 1))[:n]
    rng.shuffle(claims)
    counts: dict[str, int] = {}
    docs = []
    for i in range(n):
        spec = make_spec(rng, i, claims[i], counts)
        docs.append({
            "doc_id": f"syn-{i:04d}", "dataset": "synthetic", "locale": spec["locale"],
            "layout": spec["layout"], "text": render(spec), "gt": ground_truth(spec),
            "labeled_fields": ["invoice_number", "invoice_date", "due_date", "po_number", "vendor_name",
                               "currency", "subtotal", "tax", "discount", "total", "line_items"],
            "claim": spec["claim"], "spec": _plain(spec),
        })
    # 50 dev / 150 test by document, stratified by planted claim so every class appears in dev
    split_rng = random.Random(seed + 1)
    n_dev_total = 50 if n >= 200 else 25
    for claim in CLAIMS:
        idx = [i for i, d in enumerate(docs) if d["claim"] == claim]
        split_rng.shuffle(idx)
        n_dev = round(len(idx) * n_dev_total / n)
        for rank, i in enumerate(idx):
            docs[i]["split"] = "dev" if rank < n_dev else "test"
    return docs


def main() -> None:
    docs = generate()
    out = DATA / "synthetic.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    from collections import Counter
    print("wrote", len(docs), "invoices to", out)
    print("layouts:", dict(Counter(d["layout"] for d in docs)))
    print("locales:", dict(Counter(d["locale"] for d in docs)))
    print("claims:", dict(Counter(d["claim"] for d in docs)))
    print("splits:", dict(Counter(d["split"] for d in docs)))
    rows = [len(d["gt"]["line_items"]) for d in docs]
    print("rows: min", min(rows), "max", max(rows))
    for f in ("due_date", "po_number", "discount", "tax"):
        print(f"absent {f}:", sum(d["gt"][f] is None for d in docs))
    print("credit lines:", sum(any(Decimal(l["line_amount"]) < 0 for l in d["gt"]["line_items"]) for d in docs))
    print("wrapped descriptions:", sum(any(len(l["description"]) > 40 for l in d["gt"]["line_items"]) for d in docs))
    print("rate shown in header:", sum(d["spec"]["show_rate_in_header"] for d in docs))


if __name__ == "__main__":
    main()
