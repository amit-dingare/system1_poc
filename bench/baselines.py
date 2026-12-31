"""Baselines: regex rules (extraction), majority class (decisions, doc types), TF-IDF + logistic
regression (doc types; the only model here trained on our labels, on the RVL-CDIP train split).

The regex rules were written against the synthetic layouts' label wording, so on synthetic data
they are an optimistic baseline; on CORD they only use generic receipt patterns.
"""

from __future__ import annotations

import re
import time
from typing import Any

NUM = r"[-(]?(?:[$€£]|Rp)?\s?-?\d[\d.,' ]*\d(?:\)|-)?|[-(]?(?:[$€£]|Rp)?\s?-?\d"
DATE = (r"\d{4}-\d{2}-\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}(?:st|nd|rd|th)?\.?\s+[A-Za-zäé]{3,9}\.?\s+\d{4}"
        r"|[A-Z][a-z]{2,8}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}-[A-Z][a-z]{2}-\d{4}")


def _last_number(line: str) -> str | None:
    found = re.findall(NUM, line)
    found = [f.strip() for f in found if re.search(r"\d", f)]
    return found[-1] if found else None


def _label_value(text: str, labels: str, pattern: str) -> str | None:
    m = re.search(rf"(?im)(?:{labels})\s*[:#]?\s*({pattern})", text)
    return m.group(1).strip() if m else None


def regex_extract(text: str) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    fields["invoice_number"] = _label_value(
        text, r"invoice\s*(?:no\.?|number|#|id)|bill\s*#|^subject:\s*invoice|please find below invoice",
        r"[A-Z0-9][A-Z0-9\-/]*\d[A-Z0-9\-/]*")
    fields["invoice_date"] = _label_value(
        text, r"invoice date|issue date|tax point / date|\bdate|issued|dated", DATE)
    fields["due_date"] = _label_value(text, r"due date|payment due|due by|\bdue", DATE)
    po = _label_value(text, r"p\.o\.\s*number|customer po|purchase order|your order ref\.?|^po",
                      r"[A-Z0-9][A-Z0-9\-]*\d[A-Z0-9\-]*")
    fields["po_number"] = po
    if m := re.search(r"(?im)^supplier:\s*(.+)$", text):
        vendor = m.group(1)
    elif m := re.search(r"from ([A-Z][^,\n]+?), dated", text):
        vendor = m.group(1)
    else:
        first = next((l for l in text.splitlines() if l.strip()), "")
        vendor = re.sub(r"\s{2,}INVOICE.*$|^=+\s*|\s*=+$", "", first.strip())
    fields["vendor_name"] = vendor.strip() or None
    cur = re.search(r"\b(USD|EUR|GBP|IDR)\b", text)
    sym = re.search(r"[$€£]", text)
    fields["currency"] = cur.group(1) if cur else {"$": "USD", "€": "EUR", "£": "GBP"}.get(sym.group(0)) if sym else None
    amounts = {"subtotal": r"sub-?\s?total|net amount|net total|^net\b",
               "discount": r"less discount|discount(?! terms| of \d+% applied)|deducted a discount",
               "tax": r"sales tax|^tax\b|\bvat\b(?! reg)|tax comes to|^tax @|pb1",
               "total": r"^total\b|total amount due|total due|amount due|balance due|amount payable|^total:"}
    lines = text.splitlines()
    for name, labels in amounts.items():
        value = None
        for line in lines:
            if re.search(rf"(?i){labels}", line) and not re.search(r"(?i)rate[: ]|%\s*$|reg no", line):
                if name == "subtotal" and re.search(r"(?i)total amount|total due|^total", line) and "sub" not in line.lower() and "net" not in line.lower():
                    continue
                if name == "total" and re.search(r"(?i)sub-?\s?total", line):
                    continue
                value = _last_number(line)
                if value:
                    break
        fields[name] = value
    return {"fields": fields, "line_items": regex_lines(text)}


def regex_lines(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    totals = re.compile(r"(?i)^\s*(sub-?total|subtotal|net|total|tax|vat|discount|less|balance|amount due|cash|change|sales tax)")
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or totals.search(line.strip("| ")):
            if rows and not line.strip():
                rows[-1]["_closed"] = True
            continue
        if m := re.match(r"(?i)^item \d+:\s*(.+?);\s*qty\s*(\S+)\s*@\s*(\S+)\s*=\s*(\S+)$", line):
            rows.append({"description": m[1], "quantity": m[2], "unit_price": m[3], "line_amount": m[4]})
            continue
        if m := re.match(r"^- (\S+) x (.+?) at (\S+) each: (\S+)$", line):
            rows.append({"description": m[2], "quantity": m[1], "unit_price": m[3], "line_amount": m[4]})
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 4 and cells[0] and not cells[0].startswith("---") and cells[0].lower() != "item":
                if cells[1] or cells[3]:
                    rows.append({"description": cells[0], "quantity": cells[1], "unit_price": cells[2], "line_amount": cells[3]})
                elif rows:
                    rows[-1]["description"] += " " + cells[0]
            continue
        m = re.match(rf"^\s*(?:\d+\s{{2,}})?(.+?)\s{{2,}}(-?[\d.,]+)\s+({NUM})\s+({NUM})\s*$", line)
        if m and re.search(r"[A-Za-z]", m[1]):
            rows.append({"description": m[1].strip(), "quantity": m[2], "unit_price": m[3], "line_amount": m[4]})
            continue
        # receipt style: "1X Item @28,000 28,000" or "Item 2 50,000"
        m = re.match(rf"^(\d+)\s?[xX]?\s+(.+?)\s+(?:@\s?({NUM})\s+)?({NUM})$", line)
        if m and re.search(r"[A-Za-z]", m[2]):
            rows.append({"description": m[2], "quantity": m[1], "unit_price": m[3], "line_amount": m[4]})
            continue
        if rows and raw.startswith("    ") and not re.search(r"\d+[.,]\d{2}\s*$", line) and not rows[-1].get("_closed"):
            rows[-1]["description"] += " " + line.strip()
    for r in rows:
        r.pop("_closed", None)
    return rows


def run_regex(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for d in docs:
        start = time.perf_counter()
        try:
            res = regex_extract(d["text"])
            rec = {"id": d["doc_id"], "status": "ok", **res}
        except Exception as exc:  # recorded as a failure, never dropped
            rec = {"id": d["doc_id"], "status": "error", "error": repr(exc)}
        rec["latency_s"] = time.perf_counter() - start
        out.append(rec)
    return out


def majority(train_labels: list[str]) -> str:
    from collections import Counter
    counts = Counter(train_labels)
    top = max(counts.values())
    return sorted(k for k, v in counts.items() if v == top)[0]  # deterministic tie-break


def tfidf_fit_predict(train_texts, train_labels, dev_texts, dev_labels, test_texts, options):
    """Fit on train, choose C on dev macro-F1, predict dev and test. Returns predictions and probs."""
    import warnings
    import numpy as np
    warnings.filterwarnings("ignore", message=".*'C' was deprecated.*")  # sklearn 1.10 renames C; same model
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=100_000)
    x_train = vec.fit_transform(train_texts)
    x_dev, x_test = vec.transform(dev_texts), vec.transform(test_texts)
    best = None
    for c in (0.3, 1, 3, 10, 30):
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(x_train, train_labels)
        score = f1_score(dev_labels, clf.predict(x_dev), average="macro")
        if best is None or score > best[0]:
            best = (score, c, clf)
    clf = best[2]
    order = [list(clf.classes_).index(o) for o in options]
    return {"C": best[1], "dev_macro_f1": best[0],
            "dev_pred": list(clf.predict(x_dev)), "dev_probs": np.asarray(clf.predict_proba(x_dev))[:, order],
            "test_pred": list(clf.predict(x_test)), "test_probs": np.asarray(clf.predict_proba(x_test))[:, order]}
