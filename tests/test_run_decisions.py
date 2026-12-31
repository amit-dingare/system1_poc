"""Offline checks of the Decisions API runner: request shape, answer parsing, masking and failures."""

import io
import json
import urllib.error

import pytest

from bench import prompts as P, run_claude as RC, run_decisions as D, run_hosted as H

PAIR = {"invoice_a": "INV 1", "invoice_b": "INV 2"}
ROWS = {"discount_v2": {"invoice": "INV 1"}, "duplicate_v2": PAIR, "claim": {"invoice": "INV 1"},
        "doctype_flat": {"text": "SSN 123-45-6789 memo"}, "doctype_binary": {"text": "page"}}


@pytest.mark.parametrize("job", D.JOBS)
def test_document_text_matches_the_other_hosted_models(job):
    assert RC.build(job, ROWS[job])[1].startswith(D.body_text(job, ROWS[job]) + "\n\nQuestion:")


@pytest.mark.parametrize("model", D.MODELS)
def test_ssn_is_masked_in_the_request(model):
    assert "123-45-6789" not in json.dumps(D.request(model, "doctype_flat", ROWS["doctype_flat"])[1])


def test_openai_request_and_answers():
    _, body = D.request("gpt-6-luna-decisions", "discount_v2", ROWS["discount_v2"])
    assert body["model"] == "gpt-6-luna"
    assert [(q["name"], q["type"]) for q in body["questions"]] == [("noul", "predicate"), ("ab", "choice"), ("ba", "choice")]
    assert body["questions"][2]["choices"][0] == {"value": "A", "description": P.DISCOUNT_AB_V2["B"]}

    def ch(name, a):
        return {"type": "choice", "name": name, "choice": "A" if a >= .5 else "B", "confidence": .1,
                "probabilities": [{"value": "B", "probability": 1 - a}, {"value": "A", "probability": a}]}
    d = {"answers": [{"type": "predicate", "name": "noul", "probability": .9}, ch("ba", .2), ch("ab", .7)],
         "usage": {"input_tokens": 100}}
    rec = D.parse("openai", "discount_v2", "x", d, 1.0)
    assert rec["status"] == "ok" and rec["answers"]["noul"]["pred"] == "yes"
    assert rec["answers"]["ab"]["probs"]["A"] == .7 and rec["answers"]["ba"]["pred"] == "B"
    d["answers"][1] = {"type": "refusal", "name": "ba"}
    assert D.parse("openai", "discount_v2", "x", d, 1.0)["status"] == "refused"


def test_gemini_answers_and_invalid_output():
    probs = {k: .25 for k in P.CLAIM_TYPES}
    d = {"answers": {"claim": {"type": "choice", "choice": "no_issue", "probabilities": probs}},
         "usage": {"total_input_tokens": 7}}
    rec = D.parse("gemini", "claim", "x", d, 1.0)
    assert rec["status"] == "ok" and rec["usage"]["input_tokens"] == 7
    del probs["no_issue"]
    assert D.parse("gemini", "claim", "x", d, 1.0)["status"] == "invalid"
    assert D.parse("gemini", "claim", "x", {}, 1.0)["status"] == "invalid"


def _err(status, code, msg="secret page text"):
    return urllib.error.HTTPError("u", status, "m", {}, io.BytesIO(json.dumps({"error": {"code": code, "message": msg}}).encode()))


def test_errors_are_sorted_and_never_repeat_the_message():
    assert D.http_error(_err(400, "safety"), "gemini") == (True, "safety")
    blocked, why = D.http_error(_err(400, "invalid_argument"), "gemini")
    assert not blocked and "secret" not in why
    with pytest.raises(H.Stop):
        D.http_error(_err(401, "bad_key"), "openai")


def test_cost():
    assert abs(D.cost({"input_tokens": 1_000_000, "cache_write_tokens": 1_000_000}) - 0.125) < 1e-9
