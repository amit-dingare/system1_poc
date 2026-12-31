# System 1 models for AP recovery audit work: benchmark report

Test split, run once after tuning on dev. 95% bootstrap intervals, resampled by document. Every option, plus dev numbers, is in `results/test/metrics.md` and `results/dev/metrics.md`. Per-document CSVs are in `results/<split>/`. Commands to reproduce it are in `README.md`. Paid calls need `--approved-usd`.

## Recommendations

| Job | Recommendation |
|---|---|
| Header fields and totals | **Clairic-flash, text input, every field requested as text** (amounts and dates parsed in Python). It is clearly best on synthetic invoices and receipts, but on real scanned invoices (DocILE) only 11% of documents have every header field right. Use it for pre-filling with human review, not for unattended use. |
| Line items | **No small open model is good enough.** The best gets 49 to 66% of rows fully right on clean synthetic invoices and 7% or less on real scans. The hosted GPT models get 80% or more on synthetic and CORD, but 21% or less on real scans. |
| Decisions | **If items can go to a hosted API, pilot gemini-decision-2** (added 2026-12-31, below): 1.00 on discount and duplicate and 0.96 on claim type, at $0.06 to $0.12 per 1,000. OpenAI's Decisions API matches it on the two yes/no questions but not on claim type (0.57). **JEV-9B is the only small open model worth piloting** (added after the main test, below). It got every synthetic discount and duplicate item right and 0.85 on claim type, but it called all 22 arithmetic errors "no issue". **Laya is not usable without training:** it is less accurate than always giving the most common answer on all three questions, and its answers flip with option order. Keep sums, tax and exact duplicate matching in Python either way. |
| If hosted frontier models are allowed | **gpt-6-luna is the cost point to beat** (comparison added after the main test, below). Its intervals overlap those of gpt-6.3-astra and Claude Opus 5.5 on every extraction and decision task, at 1/40 to 1/70 of the cost; on 16 document types they beat it (0.77 and 0.75 against 0.68). Gemini 4 Carbon is highest on CORD (header 0.97, rows 0.85) and claim type (0.99), with intervals overlapping the others, at 45 to 90 times Luna's price; Flash-Lite is cheap but clearly weaker on CORD rows (0.48) and claim type (0.78). It beats Clairic text on CORD header fields (0.90 against 0.73) and on line rows on both synthetic and CORD. On real scans (DocILE) nothing improves much: 0.11 to 0.15 for every hosted model, intervals overlapping. |
| Document classification | **If pages must stay local, label data and train a simple classifier.** TF-IDF plus logistic regression beats every local zero-shot model on 16 types (macro-F1 0.69 against 0.61 for JEV-9B, 0.42 for GLiFormer and 0.15 for Laya). **If they can go to a hosted API, start with Gemini 3.5 Flash-Lite, gemini-decision-2 or gpt-6-luna:** 0.70, 0.69 and 0.68 with no labels, at $0.26, $0.07 and $0.12 per 1,000 pages. The flagships reach 0.75 to 0.77 at $6 to $9. No model is a reliable invoice filter: the hosted ones miss 17 to 23 of 50. |

**Auto-accept at 98% precision: no document can safely skip review.** Only Clairic text on CORD had a dev threshold reaching 98%, and on test it gave 0.93 precision [0.86, 1.00] at 31% coverage. A typed-field dev threshold on synthetic wasn't tested (budget). The other options never reach 98% on dev, or give no confidence at all (regex).

## Results

**Extraction** (test; text and image inputs scored separately). "Header": share of documents with every labeled header field right. "Rows": share of rows fully right after one-to-one matching. "FF": mean false-fill rate over fields absent from the document. Failures count as wrong.

| Model (input) | Synthetic (150): header / rows / FF | CORD receipts (150): header / rows / FF | DocILE scans (100 subset): header / rows / FF |
|---|---|---|---|
| Clairic-flash, text, all-text fields | **0.95** [0.92, 0.99] / 0.49 [0.41, 0.58] / 0.00 | **0.73** [0.66, 0.81] / 0.02 [0.01, 0.04] / 0.21 | **0.11** [0.05, 0.17] / 0.02 [0.00, 0.04] / 0.29 |
| Clairic-flash, image, all-text fields | 0.60 [0.52, 0.68] / 0.55 [0.49, 0.61] / 0.04 | 0.52 [0.44, 0.61] / 0.28 [0.23, 0.34] / 0.45 | 0.01 [0.00, 0.03] / 0.07 [0.03, 0.13] / 0.38 |
| Clairic-flash, image, typed fields | 0.26 [0.19, 0.33] / **0.66** [0.61, 0.72] / 0.05 | 0.35 [0.27, 0.43] / 0.27 [0.21, 0.33] / 0.50 | 0.00 / 0.04 [0.01, 0.08] / 0.43 |
| GLiFormer, spans | 0.22 [0.15, 0.29] / 0.27 [0.23, 0.32] / 0.07 | 0.15 [0.10, 0.21] / 0.03 [0.01, 0.06] / 0.10 | 0.00 / 0.01 [0.00, 0.02] / 0.42 |
| Regex baseline | 0.71 [0.63, 0.77] / 0.98 [0.97, 0.99] / 0.05 | 0.47 [0.39, 0.55] / 0.53 [0.44, 0.62] / 0.05 | 0.00 / 0.00 / 0.22 |
| *Comparison:* gpt-6.3-astra, text | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] / 0.00 | 0.95 [0.92, 0.99] / 0.82 [0.75, 0.88] / 0.12 | 0.11 [0.05, 0.17] / 0.21 [0.11, 0.33] / 0.31 |
| *Comparison:* Claude Opus 5.5, text | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] / 0.00 | 0.92 [0.87, 0.96] / 0.81 [0.73, 0.87] / 0.12 | 0.15 [0.08, 0.22] / 0.21 [0.11, 0.32] / 0.28 |
| *Comparison:* gpt-6-luna, text | 0.99 [0.98, 1.00] / 0.99 [0.98, 1.00] / 0.00 | 0.90 [0.85, 0.95] / 0.80 [0.73, 0.87] / 0.12 | 0.11 [0.06, 0.17] / 0.12 [0.07, 0.20] / 0.24 |
| *Comparison:* Gemini 4 Carbon, text | 0.99 [0.98, 1.00] / 0.98 [0.95, 1.00] / 0.00 | 0.97 [0.93, 0.99] / 0.85 [0.80, 0.90] / 0.06 | 0.11 [0.05, 0.17] / 0.17 [0.08, 0.27] / 0.34 |
| *Comparison:* Gemini 3.5 Flash-Lite, text | 0.99 [0.98, 1.00] / 0.99 [0.98, 1.00] / 0.00 | 0.83 [0.77, 0.89] / 0.48 [0.38, 0.58] / 0.27 | 0.06 [0.02, 0.11] / 0.10 [0.06, 0.16] / 0.39 |

Typed-field Clairic text and GLiFormer typed are in `metrics.md`; both are worse. Clairic image (all-text fields) on DocILE, per field: total 0.97, invoice date 0.86, vendor 0.64, invoice number 0.55. The regex baseline was written against the synthetic layouts, so its synthetic score is optimistic by construction.

**Decisions** (150 synthetic test items each). Each result is the option chosen on dev (`bench/tuned.py`). ECE = calibration error, before → after a temperature fitted on dev.

| Question | Majority: accuracy / macro-F1 | JEV-9B: accuracy / macro-F1 | JEV-9B ECE | Laya: accuracy / macro-F1 | Laya ECE |
|---|---|---|---|---|---|
| Discount yes/no | 0.67 / 0.40 | **1.00** [1.00, 1.00] / **1.00** [1.00, 1.00] | 0.03 → 0.00 | 0.63 [0.56, 0.71] / 0.53 [0.46, 0.62] | 0.10 → 0.07 |
| Duplicate pair | 0.50 / 0.33 | **1.00** [1.00, 1.00] / **1.00** [1.00, 1.00] | 0.01 → 0.00 | 0.47 [0.39, 0.55] / 0.46 [0.38, 0.54] | 0.17 → 0.04 |
| Claim type, 4 classes | 0.60 / 0.19 | **0.85** [0.79, 0.91] / **0.72** [0.71, 0.73] | 0.15 → 0.05 | 0.23 [0.17, 0.30] / 0.19 [0.13, 0.24] | 0.50 → 0.11 |

JEV-9B's 22 claim-type misses are exactly the 22 arithmetic errors, all answered "no issue" at 0.51 to 0.74 confidence. Its 90 correct "no issue" answers have a median of 0.66, so a confidence cut-off wouldn't separate the two.

With the original wording, Laya answers "yes" on 140 of 150 discount questions with `noul`, and on 150 of 150 with A/B. For 11 of 17 Laya question variants, the fitted temperature reached its upper bound (20), meaning its confidence carries no information. Laya cut 0 inputs at `max_len=8192`.

**Hosted System 1 APIs** (added 2026-12-31). Typed questions in, a probability per option out, no generated text. Same questions as Laya and JEV-9B; they can't return free text, so extraction doesn't apply. Accuracy, with ECE as shipped:

| Question | gemini-decision-2 | gpt-6-luna through OpenAI's Decisions API | gpt-6-luna as a language model |
|---|---|---|---|
| Discount yes/no | 1.00 [1.00, 1.00], ECE 0.00 | 1.00 [1.00, 1.00], ECE 0.00 | 1.00 [1.00, 1.00] |
| Duplicate pair | 1.00 [1.00, 1.00], ECE 0.00 | 1.00 [1.00, 1.00], ECE 0.00 | 0.98 [0.95, 1.00] |
| Claim type, 4 classes | 0.96 [0.93, 0.99], ECE 0.01 | 0.57 [0.49, 0.64], ECE 0.11 | 0.95 [0.91, 0.98] |

gemini-decision-2 found all 22 arithmetic errors; its six misses are clean invoices called arithmetic errors, four of them at 0.87 confidence or higher. OpenAI's Decisions API called 62 of 90 clean invoices arithmetic errors. The language-model run of the same model also differs in instructions and output format, so the cause isn't isolated. Swapping option order changed none of gemini-decision-2's 300 answers and 9 of 150 duplicate answers from OpenAI's; its headline duplicate form is the direct yes/no question, chosen on dev.

**Document classification** (RVL-CDIP, 800 test pages, 50 per type, OCR text; hosted models saw it with Social Security numbers masked)

| Model | 16 types: accuracy / macro-F1 | Two-step: macro-F1 | Invoice vs rest: precision / recall (local: dev cut-off; hosted: direct answer) |
|---|---|---|---|
| Gemini 4 Carbon | 0.77 [0.74, 0.80] / 0.77 [0.74, 0.80] | not run | 0.97 [0.89, 1.00] / 0.62 [0.49, 0.75] |
| gpt-6.3-astra | 0.77 [0.74, 0.79] / 0.77 [0.74, 0.80] | not run | 0.93 [0.83, 1.00] / 0.56 [0.43, 0.70] |
| Claude Opus 5.5 | 0.74 [0.72, 0.78] / 0.75 [0.72, 0.78] | not run | 0.89 [0.77, 0.97] / 0.62 [0.49, 0.75] |
| Gemini 3.5 Flash-Lite | 0.69 [0.66, 0.73] / 0.70 [0.67, 0.73] | not run | 0.87 [0.75, 0.97] / 0.66 [0.53, 0.79] |
| gpt-6-luna | 0.68 [0.65, 0.71] / 0.68 [0.65, 0.71] | not run | 0.75 [0.61, 0.87] / 0.60 [0.47, 0.74] |
| gemini-decision-2 | 0.68 [0.65, 0.71] / 0.69 [0.66, 0.72] | not run | 0.71 [0.56, 0.84] / 0.58 [0.45, 0.71] |
| gpt-6-luna, Decisions API | 0.64 [0.60, 0.67] / 0.65 [0.61, 0.68] | not run | 0.93 [0.83, 1.00] / 0.54 [0.40, 0.68] |
| TF-IDF + logistic regression (trained on 2,077 pages) | 0.68 [0.65, 0.71] / 0.69 [0.65, 0.71] | – | 0.70 [0.56, 0.83] / 0.64 [0.50, 0.77] |
| JEV-9B | 0.61 [0.57, 0.64] / 0.61 [0.57, 0.64] | not run | 0.67 [0.54, 0.80] / 0.62 [0.49, 0.75] |
| GLiFormer `classify()` | 0.44 [0.41, 0.48] / 0.42 [0.39, 0.45] | 0.38 [0.35, 0.41] | 0.36 [0.26, 0.46] / 0.62 [0.49, 0.76] |
| Laya | 0.17 [0.14, 0.20] / 0.15 [0.12, 0.17] | 0.11 [0.09, 0.13] | 0.37 [0.14, 0.59] / 0.14 [0.05, 0.24] |
| Majority baseline | 0.06 / 0.01 | – | always "other": accuracy 0.94, recall 0 |

98 of the 800 pages have fewer than 10 OCR words. Without them, GLiFormer reaches macro-F1 0.44 and TF-IDF 0.68 (tables in `metrics.md`). The two-step grouping, defined on dev, made Laya and GLiFormer worse, so it wasn't run for JEV-9B. JEV-9B trails TF-IDF by 0.08 macro-F1 [0.04, 0.11] on the same pages; on invoice vs rest the F1 gap is 0.02 [-0.09, 0.13], which 50 invoices can't settle. On the same pages, the macro-F1 gain over TF-IDF is 0.09 [0.05, 0.12] for Gemini 4 Carbon and gpt-6.3-astra and 0.07 [0.03, 0.10] for Claude Opus 5.5; Flash-Lite, gpt-6-luna and gemini-decision-2 can't be told apart from it. OpenAI's Decisions API is 0.04 lower [0.00, 0.08]; it refused all 23 pages with no OCR text, counted as wrong. On invoice vs rest no hosted model clearly beats TF-IDF, and 14 of the 50 invoices were missed by all seven. RVL-CDIP is old and public, so hosted models may have seen it in training, which would flatter them; that can't be checked here. Clairic was **not run** on RVL-CDIP: it doesn't fit this GPU, and the hosted approval covered OpenAI, Google and Anthropic only.

**Accuracy vs. API cost (comparison with hosted frontier models).** Same OCR text, same field descriptions, one JSON schema per job, provider-default reasoning, no tuning. Cost is measured spend per 1,000 documents at list price; local models have no API cost and their hardware cost isn't estimated. Full table: `results/test/accuracy_vs_cost.md`.

![Extraction: accuracy vs. API cost](results/test/accuracy_vs_cost_extraction.png)

![Decisions: accuracy vs. API cost](results/test/accuracy_vs_cost_decision.png)

![Document sorting: accuracy vs. API cost](results/test/accuracy_vs_cost_classification.png)

| Test, accuracy [95% CI] / $ per 1,000 | Discount | Duplicate | Claim type |
|---|---|---|---|
| gpt-6.3-astra | 1.00 [1.00, 1.00] / $4.85 | 1.00 [1.00, 1.00] / $7.89 | 0.98 [0.95, 1.00] / $7.63 |
| Claude Opus 5.5 | 1.00 [1.00, 1.00] / $4.39 | 1.00 [1.00, 1.00] / $6.20 | 0.95 [0.91, 0.98] / $8.88 |
| gpt-6-luna | 1.00 [1.00, 1.00] / $0.07 | 0.98 [0.95, 1.00] / $0.11 | 0.95 [0.91, 0.98] / $0.15 |
| Gemini 4 Carbon | 1.00 [1.00, 1.00] / $5.91 | 1.00 [1.00, 1.00] / $10.12 | 0.99 [0.98, 1.00] / $13.22 |
| Gemini 3.5 Flash-Lite | 1.00 [1.00, 1.00] / $0.22 | 1.00 [1.00, 1.00] / $0.36 | 0.78 [0.71, 0.85] / $0.23 |
| gemini-decision-2 | 1.00 [1.00, 1.00] / $0.07 | 1.00 [1.00, 1.00] / $0.12 | 0.96 [0.93, 0.99] / $0.06 |
| gpt-6-luna, Decisions API | 1.00 [1.00, 1.00] / $0.08 | 1.00 [1.00, 1.00] / $0.13 | 0.57 [0.49, 0.64] / $0.06 |
| JEV-9B (local, no API cost) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.85 [0.79, 0.91] |
| Laya (local) / majority | 0.63 / 0.67 | 0.47 / 0.50 | 0.23 / 0.60 |

Extraction cost per 1,000 documents: gpt-6.3-astra $10 to $34, Claude Opus 5.5 $11 to $26, Gemini 4 Carbon $18 to $36, Gemini 3.5 Flash-Lite $0.71 to $2.29, gpt-6-luna $0.23 to $0.60, Clairic text $1.53 to $41, Clairic image about $1. Sorting pages costs $6.78, $6.16, $9.17, $0.26 and $0.12 (same model order), and $0.07 to $5.38 for invoice vs rest. The decision items are synthetic and generated from simple rules, so near-perfect scores here say little about real audit questions. The claim-type question includes "arithmetic error", which lets the model check sums itself, against this benchmark's rule; keep that check in Python in practice. Model confidences are self-reported; Claude ran at effort `medium` with no refusal fallback (none refused). Gemini 4 Carbon finished on 2026-12-30 after the Gemini account was funded; its one synthetic failure is a truncated answer, counted as wrong. Gemini 3.5 Flash-Lite's dev and part of its test ran on the free tier.

**Speed and memory** (medians on this machine after warm-up):
- **Laya:** 0.05 to 0.07 s per question, 2.0 GB of GPU memory.
- **JEV-9B:** about 1 s per question or page, 9.8 GB of GPU memory plus about 8 GB of system memory, because its 18 GB of weights don't fit the 12 GB GPU.
- **GLiFormer:** 0.4 to 0.8 s per document for extraction and 0.15 s per page for classification, 4.3 GB of GPU memory.
- **gpt-6.3-astra / gpt-6-luna / Claude Opus 5.5 (hosted, extraction):** median 2.8 to 7.7 s / 2.3 to 4.7 s / 2.2 to 6.0 s per document.
- **Hosted models, document classification:** median 0.6 s per page for Gemini 3.5 Flash-Lite, 0.7 to 0.9 s for gpt-6-luna, 0.9 s for Claude Opus 5.5, 1.7 s for gpt-6.3-astra and 3.6 to 4.3 s for Gemini 4 Carbon.
- **gemini-decision-2 and OpenAI's Decisions API (hosted):** median 0.15 to 0.18 s per question or page, network included.
- **Clairic (hosted):** about 1 s per image. Text takes 0.6 to 6 s, with a p95 of 120 s on DocILE, where 10 requests timed out.

## Most common failures

From 20 sampled test failures per model, labeled by cause. RVL-CDIP was reviewed from labels, predictions and word counts only; I did not read its text.

- **Clairic, text:**
  - It drops line rows (17 of 20), for example 7 of 18 rows returned.
  - It copies the total into a missing subtotal: 47 of its 59 CORD false fills, all of them amounts printed elsewhere.
  - It times out on long scans (6 of 100 DocILE documents).
- **Clairic, image:**
  - False fills (11 of 20), including the text "none provided" as a PO number.
  - Invented unit prices (9 of 20), for example 18,000 for "TWIST DONUT ×2", which is the line total.
  - Character slips such as `P0459478` for `PO459478`, partly caused by my rendering of the synthetic pages.
  - With typed fields, its own parser rejects `Rp 54.000`, `$41,747.50 (USD)` and two-digit years (231 invalid fields on synthetic images).
- **GLiFormer:**
  - It puts amounts in the quantity column (17 of 20).
  - It leaves printed subtotals and taxes empty (16 of 20).
  - It returns the bill-to customer as the vendor, or the tax rate ("19%") as the tax (10 of 20).
  - Field descriptions have no effect (a probe gave identical output with a correct, a misleading or no description).
  - It cut 9 long DocILE documents at 4,096 tokens and returns nothing for near-empty pages.
- **JEV-9B:** (from labels and predictions, not a 20-item review)
  - It misses every arithmetic error on claim type (22 of 22).
  - It finds only 18% of presentations and 34% of advertisements, often calling them "handwritten".
  - Its false invoices are mostly budgets and forms (11 of 15).
- **Laya:**
  - It calls exact duplicate copies "not duplicates" (for example `pair-syn-0126`).
  - It is wrong at confidence 1.00 on claim type (for example `claim-syn-0013`).
  - It labels 363 of 800 pages "email".
- **Regex baseline:**
  - It misses values outside its patterns (14 of 20).
  - It drops rows on unfamiliar tables (9 of 20).
  - It grabs the wrong number (tax `-2026`).

## Is training a simple classifier worth it?

Yes, for document types that must stay local. With about 130 labeled pages per type, TF-IDF reaches macro-F1 0.69 against 0.61 for the best local zero-shot model, JEV-9B. If pages can go to a hosted API, probably not: the cheap hosted models match it without labels. For an invoice filter alone the case is weaker: precision is 0.70 against JEV-9B's 0.67, with overlapping intervals. For extraction, hand-written regex rules beat every model on line items whenever the layout was known.

## What this test does not show

- **Data:**
  - The synthetic invoices are clean typed text in 6 layouts, with no scans, stamps or handwriting, and the image runs use pages rendered from that text.
  - CORD receipts are Indonesian retail receipts.
  - DocILE (older US scans) is the only real-invoice data. Its `order_id` often isn't the customer PO (PO accuracy is at most 0.41 for every model), and its scores aren't comparable to the leaderboard, which matches boxes.
  - RVL-CDIP is old scanned tobacco-industry paperwork with label noise, so a few points mean nothing.
- **Tuning:** one round, on 50 dev documents per dataset. Picking the best of 8 Laya variants flattered the chosen one; its test scores are lower than on dev.
- **Not run:**
  - Clairic 27B (it doesn't fit the GPU, and the hosted version was over budget).
  - Clairic on RVL-CDIP (outside the hosted approval).
  - Hosted models on RVL-CDIP dev beyond a 5-page trial, so they have no dev cut-off.
  - Clairic typed text on synthetic and DocILE test.
  - Clairic text on 50 of the 150 DocILE test documents (budget).

## Deviations and changes to note

- **Model cards versus the spec:**
  - Laya ships as 0.7.0 (the card says 0.5), with no route or abstain output.
  - GLiFormer needs a GitHub install with `transformers==5.22.2`, gives no per-field scores (confidence comes from a threshold sweep), caps input at 4,096 tokens and ignores descriptions.
  - The hosted Clairic allows 32 images where the card says 4 (I used 4), and refuses `source_only` on line-item columns.
- **Scoring fixes after the first test scoring:** two normalizer bugs were fixed for every model, with unit tests (133 pass now, including later additions). A parenthesized currency note such as `(USD)` broke parsing, and runs of separate numbers were glued into one. No model, prompt or threshold changed.
- **Spend:** Clairic used $15.56 at list price (about $0.29 within the free allowance), plus the $5 per month Workers Paid plan. The comparison used $27.59 on OpenAI (gpt-6.3-astra $27.10, gpt-6-luna $0.49), $24.56 on Anthropic (Claude Opus 5.5), and $35.36 at list price on Gemini (Carbon $33.89, Flash-Lite $1.47, part of it on the free tier). RVL-CDIP accounts for $29.63 of that. The user raised the OpenAI + Gemini cap from $40 to $45 and then $80 on 2026-12-30; $62.95 used.
- **JEV-9B:** added after the main test (2026-12-30), run locally at a pinned revision (`autotrust/AutoTrust-Decider-Mini-9B`, where the card's `autotrust/JEV-9B` now redirects), with Laya's question wording unchanged. Its headline question form was fixed from dev before the discount and duplicate test runs. The test split ran once. Windows crashed twice during its dev runs (cause not confirmed); one damaged cache line was removed and that page rerun.
- **Hosted System 1 APIs:** added on 2026-12-31, after the other test scores were known. Question wording was already fixed, and the headline question forms were recorded in `bench/tuned.py` from dev before the test run, which ran once. They cost $0.37 at list price ($0.19 OpenAI, $0.18 Google), on top of the spend above. The user approved sending masked RVL-CDIP pages to both; OpenAI's Decisions API documents no `store` setting.
- **Comparison runs:** added after the main test, with prompts fixed before any call and no tuning. RVL-CDIP was first kept local; on 2026-12-30 the user approved sending it to OpenAI, Google (paid tier) and Anthropic, with Social Security numbers masked (6 of 800 test pages changed). Local models saw the unmasked text. Gemini 4 Carbon refused 5 classification requests, counted as wrong. Gemini's free tier may let Google use what was sent on it (synthetic, CORD and DocILE text only). The spend log was rebuilt from the cached answers once after parallel writes damaged it.

## Next test worth running

Run Clairic text on 200 to 300 real supplier invoices that you are permitted to use (this test deliberately used none), labeled by AP staff, scoring header fields only. Add a Python plausibility layer that checks subtotal + tax = total and rejects placeholder answers, and measure precision and coverage of that combination. Test line items separately, against regex rules written for the top vendors' layouts.
