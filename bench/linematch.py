"""One-to-one matching of predicted line items to true line items, and per-row/per-column scores.

Rows are paired with the Hungarian algorithm on a similarity that rewards each equal column
(+1) and description token overlap (Jaccard, 0..1). A pair with zero similarity is not a match.
After pairing, every comparison is exact after normalization:

- row fully correct: every scored column equal, where a true null must be predicted null;
- row share fully correct = fully correct rows / (true rows + predicted rows - matched pairs),
  so missed rows and invented rows both count against it;
- column F1: a true positive is a matched pair whose column values are equal and non-null;
  precision divides by predicted non-null values in all predicted rows, recall by true non-null
  values in all true rows.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .normalize import normalize_field

COLUMNS = ("description", "quantity", "unit_price", "line_amount")


def normalize_row(row: dict[str, Any] | None, locale: str, columns: Sequence[str] = COLUMNS) -> dict[str, Any]:
    row = row or {}
    return {c: normalize_field(c, row.get(c), locale) for c in columns}


def _tokens(value: Any) -> set[str]:
    return set(value.split()) if isinstance(value, str) else set()


def similarity(a: dict[str, Any], b: dict[str, Any], columns: Sequence[str]) -> float:
    score = 0.0
    for c in columns:
        if c == "description":
            ta, tb = _tokens(a.get(c)), _tokens(b.get(c))
            if ta and tb:
                score += len(ta & tb) / len(ta | tb)
        elif a.get(c) is not None and a.get(c) == b.get(c):
            score += 1.0
    return score


def match_rows(true_rows: list[dict[str, Any]], pred_rows: list[dict[str, Any]],
               columns: Sequence[str] = COLUMNS) -> list[tuple[int, int]]:
    """Pairs (true index, predicted index) of already-normalized rows."""
    if not true_rows or not pred_rows:
        return []
    sim = np.array([[similarity(t, p, columns) for p in pred_rows] for t in true_rows])
    rows, cols = linear_sum_assignment(-sim)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if sim[r, c] > 0]


def score_line_items(true_rows: Iterable[dict[str, Any]] | None, pred_rows: Iterable[dict[str, Any]] | None,
                     locale: str = "us", columns: Sequence[str] = COLUMNS) -> dict[str, Any]:
    t = [normalize_row(r, locale, columns) for r in (true_rows or [])]
    p = [normalize_row(r, locale, columns) for r in (pred_rows or []) if isinstance(r, dict)]
    pairs = match_rows(t, p, columns)
    out: dict[str, Any] = {
        "n_true": len(t), "n_pred": len(p), "n_matched": len(pairs),
        "rows_fully_correct": sum(all(t[i][c] == p[j][c] for c in columns) for i, j in pairs),
    }
    out["row_union"] = len(t) + len(p) - len(pairs)
    for c in columns:
        out[f"{c}_tp"] = sum(t[i][c] is not None and t[i][c] == p[j][c] for i, j in pairs)
        out[f"{c}_pred"] = sum(r[c] is not None for r in p)
        out[f"{c}_true"] = sum(r[c] is not None for r in t)
    return out


def f1(tp: int, n_pred: int, n_true: int) -> tuple[float, float, float]:
    precision = tp / n_pred if n_pred else (1.0 if n_true == 0 else 0.0)
    recall = tp / n_true if n_true else (1.0 if n_pred == 0 else 0.0)
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f
