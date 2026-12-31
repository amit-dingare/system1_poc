# Accuracy vs. API cost

- Accuracy: extraction = share of documents with every labelled header field correct; decisions =
  accuracy; classification = macro-F1. 95% bootstrap intervals resampled by document, from the JSON.
- Cost: measured API spend per 1,000 documents, mean over every call in the ledgers (dev + test),
  at list price. Clairic = Cloudflare Workers AI neurons as logged by bench/run_clairic.py. Gemini
  Flash-Lite ran partly on the free tier (not for classification): always plotted at list price.
- Local models (GLiFormer, Laya, JEV-9B, regex, majority) have no API cost and are drawn in a separate
  "local" column; their hardware cost is not estimated.
- Only the dev-chosen variant of each model is plotted (bench/tuned.py); every variant is in metrics.md.
- Quadrant lines sit at the median cost of the hosted models and the median accuracy of all points in
  that panel: a reading aid, not a threshold.

| Task | Model | Accuracy [95% CI] | API cost per 1,000 docs |
|---|---|---|---|
| Extraction: synthetic | Clairic text | 0.94 [0.86, 1.00] | $30.66 |
| Extraction: synthetic | Clairic image | 0.60 [0.46, 0.72] | $1.51 |
| Extraction: synthetic | Opus 5.5 | 1.00 [1.00, 1.00] | $24.76 |
| Extraction: synthetic | gpt-6.3-astra | 1.00 [1.00, 1.00] | $34.35 |
| Extraction: synthetic | gpt-6-luna | 1.00 [1.00, 1.00] | $0.47 |
| Extraction: synthetic | gemini-4-carbon | 1.00 [1.00, 1.00] | $36.19 |
| Extraction: synthetic | gemini-3.5-flash-lite | 1.00 [1.00, 1.00] | $2.29 |
| Extraction: synthetic | GLiFormer | 0.18 [0.08, 0.30] | local ($0 API) |
| Extraction: synthetic | regex | 0.74 [0.62, 0.86] | local ($0 API) |
| Extraction: CORD | Clairic text | 0.62 [0.48, 0.76] | $1.53 |
| Extraction: CORD | Clairic image | 0.50 [0.36, 0.64] | $1.04 |
| Extraction: CORD | Opus 5.5 | 0.90 [0.82, 0.98] | $11.09 |
| Extraction: CORD | gpt-6.3-astra | 0.84 [0.72, 0.92] | $9.96 |
| Extraction: CORD | gpt-6-luna | 0.84 [0.74, 0.94] | $0.23 |
| Extraction: CORD | gemini-4-carbon | 0.90 [0.82, 0.96] | $17.99 |
| Extraction: CORD | gemini-3.5-flash-lite | 0.82 [0.70, 0.92] | $0.71 |
| Extraction: CORD | GLiFormer | 0.22 [0.12, 0.34] | local ($0 API) |
| Extraction: CORD | regex | 0.54 [0.40, 0.68] | local ($0 API) |
| Decision: discount | majority | 0.74 [0.62, 0.86] | local ($0 API) |
| Decision: discount | Laya | 0.74 [0.62, 0.86] | local ($0 API) |
| Decision: discount | JEV-9B | 1.00 [1.00, 1.00] | local ($0 API) |
| Decision: discount | luna-decisions | 1.00 [1.00, 1.00] | $0.08 |
| Decision: discount | gemini-decision-2 | 1.00 [1.00, 1.00] | $0.07 |
| Decision: discount | Opus 5.5 | 1.00 [1.00, 1.00] | $4.39 |
| Decision: discount | gpt-6.3-astra | 1.00 [1.00, 1.00] | $4.85 |
| Decision: discount | gpt-6-luna | 1.00 [1.00, 1.00] | $0.07 |
| Decision: discount | gemini-4-carbon | 1.00 [1.00, 1.00] | $5.91 |
| Decision: discount | gemini-3.5-flash-lite | 1.00 [1.00, 1.00] | $0.22 |
| Decision: duplicate | majority | 0.52 [0.38, 0.66] | local ($0 API) |
| Decision: duplicate | Laya | 0.62 [0.48, 0.74] | local ($0 API) |
| Decision: duplicate | JEV-9B | 1.00 [1.00, 1.00] | local ($0 API) |
| Decision: duplicate | luna-decisions | 1.00 [1.00, 1.00] | $0.13 |
| Decision: duplicate | gemini-decision-2 | 1.00 [1.00, 1.00] | $0.12 |
| Decision: duplicate | Opus 5.5 | 1.00 [1.00, 1.00] | $6.20 |
| Decision: duplicate | gpt-6.3-astra | 1.00 [1.00, 1.00] | $7.89 |
| Decision: duplicate | gpt-6-luna | 1.00 [1.00, 1.00] | $0.11 |
| Decision: duplicate | gemini-4-carbon | 1.00 [1.00, 1.00] | $10.12 |
| Decision: duplicate | gemini-3.5-flash-lite | 1.00 [1.00, 1.00] | $0.36 |
| Decision: claim type | majority | 0.60 [0.46, 0.74] | local ($0 API) |
| Decision: claim type | Laya | 0.30 [0.18, 0.42] | local ($0 API) |
| Decision: claim type | JEV-9B | 0.82 [0.70, 0.92] | local ($0 API) |
| Decision: claim type | luna-decisions | 0.58 [0.44, 0.70] | $0.06 |
| Decision: claim type | gemini-decision-2 | 0.90 [0.82, 0.98] | $0.06 |
| Decision: claim type | Opus 5.5 | 0.92 [0.84, 0.98] | $8.88 |
| Decision: claim type | gpt-6.3-astra | 0.96 [0.90, 1.00] | $7.63 |
| Decision: claim type | gpt-6-luna | 0.92 [0.84, 0.98] | $0.15 |
| Decision: claim type | gemini-4-carbon | 0.98 [0.94, 1.00] | $13.22 |
| Decision: claim type | gemini-3.5-flash-lite | 0.68 [0.56, 0.80] | $0.23 |
| Classification: 16 document types | majority | 0.01 [0.00, 0.01] | local ($0 API) |
| Classification: 16 document types | TF-IDF | 0.68 [0.63, 0.72] | local ($0 API) |
| Classification: 16 document types | Laya | 0.17 [0.12, 0.21] | local ($0 API) |
| Classification: 16 document types | GLiFormer | 0.43 [0.38, 0.48] | local ($0 API) |
| Classification: 16 document types | JEV-9B | 0.61 [0.56, 0.65] | local ($0 API) |
| Classification: 16 document types | luna-decisions | 0.69 [0.63, 0.73] | $0.07 |
| Classification: 16 document types | gemini-decision-2 | 0.72 [0.66, 0.76] | $0.07 |
| Classification: 16 document types | Opus 5.5 | not run (5 of 320 pages answered) | – |
| Classification: 16 document types | gpt-6.3-astra | not run (5 of 320 pages answered) | – |
| Classification: 16 document types | gpt-6-luna | not run (5 of 320 pages answered) | – |
| Classification: 16 document types | gemini-4-carbon | not run (5 of 320 pages answered) | – |
| Classification: 16 document types | gemini-3.5-flash-lite | not run (5 of 320 pages answered) | – |
| Classification: invoice or not | majority | 0.48 [0.48, 0.49] | local ($0 API) |
| Classification: invoice or not | TF-IDF | 0.82 [0.72, 0.90] | local ($0 API) |
| Classification: invoice or not | Laya | 0.57 [0.51, 0.63] | local ($0 API) |
| Classification: invoice or not | GLiFormer | 0.53 [0.47, 0.59] | local ($0 API) |
| Classification: invoice or not | JEV-9B | 0.83 [0.74, 0.91] | local ($0 API) |
| Classification: invoice or not | luna-decisions | 0.76 [0.64, 0.86] | $0.05 |
| Classification: invoice or not | gemini-decision-2 | 0.80 [0.69, 0.88] | $0.05 |
| Classification: invoice or not | Opus 5.5 | not run (5 of 320 pages answered) | – |
| Classification: invoice or not | gpt-6.3-astra | not run (5 of 320 pages answered) | – |
| Classification: invoice or not | gpt-6-luna | not run (5 of 320 pages answered) | – |
| Classification: invoice or not | gemini-4-carbon | not run (5 of 320 pages answered) | – |
| Classification: invoice or not | gemini-3.5-flash-lite | not run (5 of 320 pages answered) | – |
