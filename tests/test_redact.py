from bench import prompts as P, run_claude as RC
from bench.redact import mask_ssn


def test_masks_common_layouts():
    for s in ("123-45-6789", "123 45 6789", "123.45.6789", "123 - 45 - 6789", "123\u201345\u20136789"):
        out, n = mask_ssn(f"id {s} end")
        assert n == 1 and not any(c.isdigit() for c in out) and len(out) == len(f"id {s} end")


def test_masks_run_together_only_after_a_mention():
    assert mask_ssn("Social Security Number: 123456789")[0] == "Social Security Number: #########"
    assert mask_ssn("SSN 123456789")[1] == 1
    assert mask_ssn("Account 123456789") == ("Account 123456789", 0)


def test_leaves_phones_dates_and_amounts():
    for s in ("212-555-0147", "(212) 555-0147", "12/31/1989", "1,234,567.89", "10017-1234"):
        assert mask_ssn(s) == (s, 0)


def test_doctype_request_is_masked_and_uses_the_shared_types():
    system, user, schema = RC.build("doctype_flat", {"doc_id": "x", "text": "RESUME SSN 123-45-6789"})
    assert "6789" not in user and "###-##-####" in user
    assert schema["properties"]["answer"]["enum"] == list(P.DOC_TYPES)
    assert all(d in user for d in P.DOC_TYPES.values())
    rec = RC.parse("doctype_flat", "x", {"answer": "resume", "confidence": 0.9}, 1.0, {})
    assert rec["answers"]["doctype"]["pred"] == "resume"


def test_invoice_job_versions_did_not_change():
    assert RC.version("claim") == "57808e4e55-ce2363d" and RC.version("discount_v2") == "2560fa2cfd-ce2363d"
    assert RC.version("extract") == "70ca168818-c520513"
