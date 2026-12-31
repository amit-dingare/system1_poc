"""Choices made on the dev split only (step 4), applied unchanged to test. Each entry gives the
dev evidence. Do not edit after the test run.

Selection rule, fixed before looking at test: per job, the candidate with the best dev macro-F1
(decisions, classification) or the best dev share of documents with all header fields correct
(extraction). Every candidate is still reported on test; the chosen one is the headline number.
"""

LAYA_DECISION = {
    # dev macro-F1 (50 items each). Candidates: noul / ab / ba / both orders averaged, x 2 wordings.
    "discount": "ab_v2",     # 0.58 [0.43, 0.71]; majority baseline 0.43; original wording 0.21-0.40
    "duplicate": "ba_v2",    # 0.59 [0.45, 0.74]; majority baseline 0.34; original wording 0.33-0.40
    "claim": "claim",        # single wording; 0.26 [0.14, 0.42]
}

# Clairic field types (dev, 50 documents per dataset). "All-text fields" asks for every value as
# printed text and normalizes it in Python; the typed version asks for number/date fields, which
# the API itself rejects as invalid on values like "Rp 54.000", "40,632.31 USD" or 2-digit years.
#   share of documents with every header field correct, typed -> all-text:
#   synthetic image 0.26 -> 0.52 | CORD text 0.32 -> 0.62 | CORD image 0.30 -> 0.50 | DocILE image 0.00 -> 0.00
#   invalid fields: 76 / 12 / 8 / 37 -> 0 / 0 / 0 / 0
# Synthetic and DocILE text were not compared (cost: about $0.03-0.04 per document per variant).
CLAIRIC_VARIANT = {"text": "--textual", "image": "--textual"}

# GLiFormer extraction: span (text) fields. Typed fields were worse on every dev dataset
# (synthetic: date 0.98 -> 0.62, total 0.90 -> 0.22). GLiFormer ignores $description (a probe with a
# correct, a misleading and no description gave identical output), so field wording was not tuned.
GLIFORMER_EXTRACT = "extract"

# Invoice vs everything else: the P(invoice) cut-off is chosen on dev for the best invoice F1
# (bench/evaluate.py, _best_cut); the plain argmax is reported too.

# Claude Opus 5.5 (comparison, bench/run_claude.py): effort level. Thinking cannot be turned off on
# this model; effort is the only control. Set before any test run.
CLAUDE_EFFORT = "medium"

# JEV-9B (added 2026-12-30, after the main test run; recorded before any JEV discount or duplicate test
# item was run). noul / ab / ba / both orders averaged all tied at dev macro-F1 1.00 (50 items each, v2
# wording), so the tie goes to the order-averaged question, which can't favour the first option.
# Every variant is still reported on test.
JEV_DECISION = {
    "discount": "both_v2",   # 1.00 [1.00, 1.00]
    "duplicate": "both_v2",  # 1.00 [1.00, 1.00]
    "claim": "claim",        # single wording; 0.72 [0.69, 0.73]
}

# Hosted System 1 APIs (added 2026-12-31, bench/run_decisions.py; recorded before any of their test
# items ran). 50 dev items each, v2 wording. Best dev macro-F1; ties go to the order-averaged question.
DECISION_API = {
    "gpt-6-luna-decisions": {
        "discount": "both_v2",   # all four forms tied at 1.00
        "duplicate": "noul_v2",  # 1.00 [1.00, 1.00]; both 0.98, ab and ba 0.96
        "claim": "claim",        # single wording; 0.72 [0.63, 0.80]
    },
    "gemini-decision-2": {
        "discount": "both_v2",   # all four forms tied at 1.00
        "duplicate": "both_v2",  # all four forms tied at 1.00
        "claim": "claim",        # single wording; 0.91 [0.79, 0.97]
    },
}
