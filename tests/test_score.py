import numpy as np

from bench.score import (apply_temperature, classification_metrics, ece, fit_temperature, pick_threshold,
                         score_extraction_doc, summarize_extraction)

DOC = {"doc_id": "d1", "split": "test", "locale": "eu",
       "labeled_fields": ["invoice_number", "po_number", "discount", "total", "line_items"],
       "gt": {"invoice_number": "RE-1", "po_number": None, "discount": "216.20", "total": "12606.76",
              "line_items": [{"description": "Bolt", "quantity": "2", "unit_price": "1.50", "line_amount": "3.00"}]}}
GOOD = {"status": "ok", "fields": {"invoice_number": "re-1", "po_number": None, "discount": "-216,20",
                                   "total": "12.606,76"},
        "conf": {"invoice_number": .99, "po_number": .9, "discount": .95, "total": .97},
        "line_items": [{"description": "bolt", "quantity": 2, "unit_price": "1,50", "line_amount": "3,00"}],
        "line_conf": .8}


def test_correct_prediction_with_format_differences():
    r = score_extraction_doc(DOC, GOOD)
    assert r["header_all_correct"] and r["doc_all_correct"] and not r["failed"]
    assert r["po_number__present"] is False and r["po_number__correct"] and not r["po_number__filled"]
    assert r["header_conf"] == .9 and r["doc_conf"] == .8


def test_false_fill_is_recorded():
    r = score_extraction_doc(DOC, {**GOOD, "fields": {**GOOD["fields"], "po_number": "PO-9"}})
    assert r["po_number__filled"] and not r["po_number__correct"] and not r["header_all_correct"]


def test_failures_are_kept_and_wrong():
    for pred in (None, {"status": "error"}, {"status": "truncated", **{k: v for k, v in GOOD.items() if k != "status"}}):
        r = score_extraction_doc(DOC, pred)
        assert r["failed"] and not r["invoice_number__correct"] and not r["doc_all_correct"]
        assert not r["po_number__filled"]          # a crash is a failure, not a false fill
        assert r["li__n_pred"] == 0 and r["header_conf"] is None


def test_missing_field_confidence_means_no_doc_confidence():
    r = score_extraction_doc(DOC, {**GOOD, "conf": {"invoice_number": .99}})
    assert r["header_conf"] is None


def test_summary_counts_failures_in_denominator():
    rows = [score_extraction_doc(DOC, GOOD), score_extraction_doc(DOC, None)]
    s = summarize_extraction(rows, n_boot=50)
    assert s["failures"] == 1 and s["invoice_number"]["exact"][0] == 0.5


def test_pick_threshold():
    conf = [.99, .98, .97, .96, .95, .90, .80]
    ok = [True, True, True, True, True, False, True]
    assert pick_threshold(conf, ok, .98) == .95       # accepting .90 would drop precision to 5/6
    assert pick_threshold(conf, ok, .80) == .80
    assert pick_threshold([.9, .8], [True, True]) is None   # fewer than 5 accepted
    assert pick_threshold([None, None], [True, True]) is None


def test_temperature_and_ece():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    correct = rng.random(2000) < 0.7                      # 70% accurate ...
    pred = np.where(correct, labels, 1 - labels)
    probs = np.where(pred[:, None] == np.arange(2), 0.99, 0.01)  # ... but 99% confident
    assert ece(probs, labels) > 0.25
    t = fit_temperature(probs, labels)
    assert t > 1 and ece(apply_temperature(probs, t), labels) < 0.03
    assert np.allclose(apply_temperature(probs, 1.0), probs)


def test_classification_failures_count_as_wrong():
    m = classification_metrics(["a", "b", "a"], ["a", None, "a"], ["a", "b"], n_boot=50, positive="b")
    assert m["failures"] == 1 and abs(m["accuracy"][0] - 2 / 3) < 1e-9
    assert m["recall"][0] == 0.0


def test_any_annotated_occurrence_counts():
    doc = {"doc_id": "d", "split": "dev", "locale": "us", "labeled_fields": ["invoice_number"],
           "gt": {"invoice_number": "IN-1", "_alternatives": {"invoice_number": ["IN-1", "INV IN-1A"]}}}
    for guess, ok in (("in-1", True), ("INV IN-1A", True), ("IN-2", False), (None, False)):
        r = score_extraction_doc(doc, {"status": "ok", "fields": {"invoice_number": guess}})
        assert r["invoice_number__correct"] is ok


def test_invalid_field_is_wrong_but_document_still_scored():
    doc = {"doc_id": "d", "split": "dev", "locale": "us", "labeled_fields": ["invoice_number", "total"],
           "gt": {"invoice_number": "A1", "total": None}}
    r = score_extraction_doc(doc, {"status": "ok", "fields": {"invoice_number": "A1", "total": None},
                                   "conf": {"invoice_number": 0.9, "total": 0.9}, "invalid_fields": ["total"]})
    assert r["invoice_number__correct"] and not r["total__correct"] and r["header_conf"] == 0.0
