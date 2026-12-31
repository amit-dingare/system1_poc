"""Offline checks of the Claude runner: request schema, answer parsing and the local-only refusal."""

import subprocess
import sys

from bench import run_claude as RC
from bench.score import score_extraction_doc


def test_schema_has_only_labeled_fields_and_is_closed():
    s = RC.extraction_schema(["invoice_number", "total", "line_items"])
    assert set(s["properties"]) == {"invoice_number", "total", "line_items", "confidence"}
    assert s["additionalProperties"] is False
    assert s["properties"]["line_items"]["items"]["additionalProperties"] is False
    assert set(s["properties"]["confidence"]["required"]) == {"invoice_number", "total", "line_items"}


def test_extraction_record_scores_like_other_models():
    doc = {"doc_id": "d1", "split": "dev", "locale": "us", "labeled_fields": ["total", "invoice_date"],
           "gt": {"total": "1,234.50", "invoice_date": "2026-03-01"}}
    data = {"total": "$1,234.50", "invoice_date": "March 1, 2026", "confidence": {"total": 0.9, "invoice_date": 1.7}}
    rec = RC.parse("extract", "d1", data, 1.0, {})
    assert rec["conf"] == {"total": 0.9, "invoice_date": 1.0}  # clipped to [0, 1]
    row = score_extraction_doc(doc, rec)
    assert row["header_all_correct"] and row["header_conf"] == 0.9


def test_decision_keys_map_to_labels():
    rec = RC.parse("discount_v2", "x", {"answer": "B", "confidence": 0.8}, 1.0, {})
    a = rec["answers"]["claude"]
    assert a["pred"] == "no" and abs(a["probs"]["no"] - 0.8) < 1e-9 and abs(a["probs"]["yes"] - 0.2) < 1e-9
    rec = RC.parse("claim", "x", {"answer": "no_issue", "confidence": 0.7}, 1.0, {})
    assert rec["answers"]["claude"]["pred"] == "no_issue"
    assert abs(sum(rec["answers"]["claude"]["probs"].values()) - 1) < 1e-9


def test_cost_uses_list_prices():
    assert abs(RC.cost({"input_tokens": 1_000_000, "output_tokens": 1_000_000}) - 24.0) < 1e-9


def test_rvl_is_refused_before_any_request():
    out = subprocess.run([sys.executable, "-m", "bench.run_claude", "--job", "extract", "--dataset", "rvl",
                          "--approved-usd", "1"], capture_output=True, text=True)
    assert out.returncode != 0 and "locally only" in (out.stdout + out.stderr)
