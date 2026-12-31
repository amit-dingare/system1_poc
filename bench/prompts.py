"""Wording shared by every model: field descriptions, document-type descriptions, questions.

Tune these on dev only. prompt_version(job) goes into every cache key, so changing a job's wording starts
new cache files for that job instead of silently mixing prompt versions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HEADER_FIELDS = {
    "invoice_number": "The invoice's own number or ID, exactly as printed.",
    "invoice_date": "The date the invoice was issued.",
    "due_date": "The payment due date, only if one is printed.",
    "po_number": "The customer's purchase order (PO) number, only if one is printed.",
    "vendor_name": "The name of the company that issued the invoice (the seller), not the customer it is billed to.",
    "currency": "The currency of the amounts: a printed code such as USD, EUR or GBP, or a symbol such as $, € or £.",
}
AMOUNT_FIELDS = {
    "subtotal": "The amount before tax and discount, as printed (often labeled subtotal or net amount).",
    "tax": "The tax or VAT money amount charged, as printed; not the tax rate or percentage.",
    "discount": "The discount amount deducted, as printed; not a tax rate. Empty if no discount is applied.",
    "total": "The final total amount due, as printed (often labeled total, amount due or balance due).",
}
LINE_FIELDS = {
    "description": "The item or service description, including any wrapped continuation lines.",
    "quantity": "The quantity billed on this line, as printed.",
    "unit_price": "The price per unit on this line, as printed.",
    "line_amount": "The amount for this line, as printed.",
}
LINE_ITEMS = "Every billed line of the invoice table, in order, including credit lines; not totals."

DOC_TYPES = {
    "advertisement": "A printed advertisement or promotional flyer for a product or brand.",
    "budget": "A table of planned or actual spending by category or period.",
    "email": "A printed email message with sender, recipient and subject lines.",
    "file_folder": "The cover or tab of a file folder, mostly blank apart from a short label.",
    "form": "A blank or filled-in form with labeled boxes or fields to complete.",
    "handwritten": "A page written mainly by hand, such as notes or a handwritten letter.",
    "invoice": "A bill from a supplier listing goods or services and the amount owed.",
    "letter": "A formal letter with a date, salutation, body text and signature.",
    "memo": "An internal memorandum with To, From, Date and Subject headings.",
    "news_article": "A newspaper or magazine article with a headline and columns of text.",
    "presentation": "A slide or overhead from a presentation with short bullet points.",
    "questionnaire": "A survey or questionnaire with numbered questions and answer choices.",
    "resume": "A curriculum vitae listing a person's education, jobs and experience.",
    "scientific_publication": "A published journal research paper with an abstract and references.",
    "scientific_report": "An internal technical or research report describing methods and results.",
    "specification": "A product or material specification listing technical properties and limits.",
}
INVOICE_VS_REST = {
    "invoice": DOC_TYPES["invoice"],
    "other": "Any other business document that is not a supplier's bill.",
}

QUESTIONS = {
    "discount": "Does the invoice deduct a discount from the amount charged?",
    "duplicate": "Are invoice_a and invoice_b the same bill submitted twice, even if a number or date differs?",
    "claim": "Which audit finding fits this invoice?",
    "doctype": "Which type of business document is this page?",
}
DISCOUNT_AB = {"A": "Yes: the invoice deducts a discount from the amount charged.",
               "B": "No: the invoice does not deduct any discount."}
DUPLICATE_AB = {"A": "Yes: both are the same bill from the same vendor submitted twice.",
                "B": "No: they are different bills."}
CLAIM_TYPES = {
    "duplicate_billing": "The same goods or services are billed more than once.",
    "missed_discount": "An agreed discount is stated but not applied to the amount charged.",
    "arithmetic_error": "A printed amount or total does not match its quantities and prices.",
    "no_issue": "The invoice shows none of these problems.",
}

# Alternative decision wording tried on dev (job suffix "_v2"): asks about visible evidence instead
# of intent. The better wording on dev macro-F1 is used on test.
QUESTIONS_V2 = {
    "discount": "Is a discount amount printed on the invoice and subtracted from the amount charged?",
    "duplicate": "Do invoice_a and invoice_b come from the same vendor and bill the same line items for the same total?",
}
DISCOUNT_AB_V2 = {"A": "A discount line or discount amount is printed and subtracted.",
                  "B": "No discount line or discount amount is printed."}
DUPLICATE_AB_V2 = {"A": "Same vendor, same line items and same total.",
                   "B": "A different vendor, different line items or a different total."}

# Two-step document classification: groups are defined from the dev split only (see
# bench/groups.py, saved in bench/doc_groups.json); None until that step has run.
_GROUPS_FILE = Path(__file__).with_name("doc_groups.json")
DOC_GROUPS: dict[str, list[str]] | None = json.loads(_GROUPS_FILE.read_text()) if _GROUPS_FILE.exists() else None


def _parts(job: str) -> list:
    """The wording a job's outputs depend on. Only these parts go into its cache version, so tuning
    one job's wording never orphans another job's cached (possibly paid) outputs."""
    if job.startswith("extract"):
        return [HEADER_FIELDS, AMOUNT_FIELDS, LINE_FIELDS, LINE_ITEMS]
    if job.startswith("discount"):
        return [QUESTIONS_V2["discount"], DISCOUNT_AB_V2] if job.endswith("_v2") else [QUESTIONS["discount"], DISCOUNT_AB]
    if job.startswith("duplicate"):
        return [QUESTIONS_V2["duplicate"], DUPLICATE_AB_V2] if job.endswith("_v2") else [QUESTIONS["duplicate"], DUPLICATE_AB]
    if job.startswith("claim"):
        return [QUESTIONS["claim"], CLAIM_TYPES]
    if job.startswith("doctype_binary"):
        return [QUESTIONS["doctype"], INVOICE_VS_REST]
    if job.startswith(("doctype_group", "doctype_within")):
        return [QUESTIONS["doctype"], DOC_TYPES, DOC_GROUPS]
    if job.startswith("doctype"):
        return [QUESTIONS["doctype"], DOC_TYPES]
    raise ValueError(f"unknown job {job!r}")


def prompt_version(job: str) -> str:
    blob = json.dumps(_parts(job), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


# Claude (comparison model, bench/run_claude.py). The shared wording above is used unchanged; these
# instructions only say how to answer. Their hash and the effort level go into Claude's cache version.
CLAUDE_EXTRACT = (
    "You extract fields from one invoice or receipt for an accounts payable audit. The document text "
    "is OCR output. Copy every value exactly as it is printed (keep currency symbols, separators and "
    "date formats as printed); never calculate, convert or infer a value that is not printed. Use null "
    "for a field that is not printed. For each header field, give your confidence from 0 to 1 that the "
    "value (or the null) is right, and one confidence for the whole line-item list.")
CLAUDE_DECIDE = (
    "You answer one question about one or two invoices for an accounts payable audit. Choose exactly "
    "one option key, and give your confidence from 0 to 1 that it is the right answer.")


CLAUDE_DOCTYPE = (
    "You answer one question about the type of one scanned business document. The page text is OCR output "
    "and may be short or garbled. Choose exactly one option key, and give your confidence from 0 to 1 "
    "that it is the right answer.")


def claude_version(job: str, effort: str) -> str:
    text = (CLAUDE_EXTRACT if job.startswith("extract") else CLAUDE_DOCTYPE if job.startswith("doctype")
            else CLAUDE_DECIDE)
    extra = hashlib.sha1(f"{text}|{effort}".encode()).hexdigest()[:6]
    return f"{prompt_version(job)}-c{extra}"
