from bench.linematch import f1, score_line_items

ROWS = [
    {"description": "Copy paper A4", "quantity": "10", "unit_price": "4.50", "line_amount": "45.00"},
    {"description": "Toner cartridge black", "quantity": "2", "unit_price": "60.00", "line_amount": "120.00"},
    {"description": "Stapler", "quantity": "1", "unit_price": "8.00", "line_amount": "8.00"},
]


def test_perfect_match_in_any_order():
    s = score_line_items(ROWS, list(reversed(ROWS)))
    assert s["n_matched"] == 3 and s["rows_fully_correct"] == 3 and s["row_union"] == 3
    for c in ("description", "quantity", "unit_price", "line_amount"):
        assert s[f"{c}_tp"] == s[f"{c}_pred"] == s[f"{c}_true"] == 3


def test_format_differences_are_normalized():
    pred = [{"description": "copy paper a4", "quantity": 10, "unit_price": "$4.5", "line_amount": "45"}]
    s = score_line_items(ROWS[:1], pred)
    assert s["rows_fully_correct"] == 1


def test_one_to_one_no_double_counting():
    # Two predictions for the same true row: only one can match.
    s = score_line_items(ROWS[:1], [ROWS[0], ROWS[0]])
    assert s["n_matched"] == 1 and s["rows_fully_correct"] == 1
    assert s["row_union"] == 2          # the extra predicted row counts against the share
    assert s["line_amount_tp"] == 1 and s["line_amount_pred"] == 2


def test_duplicate_true_rows_need_two_predictions():
    s = score_line_items([ROWS[0], ROWS[0]], [ROWS[0]])
    assert s["n_matched"] == 1 and s["row_union"] == 2 and s["rows_fully_correct"] == 1


def test_wrong_column_breaks_row_but_not_other_columns():
    pred = [dict(ROWS[1], unit_price="65.00")]
    s = score_line_items(ROWS[1:2], pred)
    assert s["n_matched"] == 1 and s["rows_fully_correct"] == 0
    assert s["unit_price_tp"] == 0 and s["line_amount_tp"] == 1 and s["description_tp"] == 1


def test_hungarian_prefers_global_best_pairing():
    true = [{"description": "widget large", "line_amount": "10.00"},
            {"description": "widget", "line_amount": "20.00"}]
    pred = [{"description": "widget", "line_amount": "20.00"},
            {"description": "widget large", "line_amount": "10.00"}]
    s = score_line_items(true, pred)
    assert s["rows_fully_correct"] == 2


def test_true_null_must_be_predicted_null_for_full_row():
    true = [{"description": "Nasi goreng", "quantity": "1", "unit_price": None, "line_amount": "25.000"}]
    ok = [{"description": "Nasi goreng", "quantity": "1", "line_amount": "25.000"}]
    filled = [{"description": "Nasi goreng", "quantity": "1", "unit_price": "25.000", "line_amount": "25.000"}]
    assert score_line_items(true, ok, "id")["rows_fully_correct"] == 1
    s = score_line_items(true, filled, "id")
    assert s["rows_fully_correct"] == 0 and s["unit_price_pred"] == 1 and s["unit_price_true"] == 0


def test_unrelated_rows_do_not_match():
    s = score_line_items(ROWS[:1], [{"description": "Freight", "line_amount": "99.00"}])
    assert s["n_matched"] == 0 and s["row_union"] == 2 and s["rows_fully_correct"] == 0


def test_empty_and_invalid_inputs():
    assert score_line_items([], [])["row_union"] == 0
    s = score_line_items(ROWS, None)
    assert s["n_pred"] == 0 and s["row_union"] == 3
    s = score_line_items(ROWS, ["not a row", None])
    assert s["n_pred"] == 0


def test_credit_lines_keep_sign():
    true = [{"description": "Return credit", "quantity": "-1", "unit_price": "8.00", "line_amount": "-8.00"}]
    assert score_line_items(true, [dict(true[0], line_amount="(8.00)")])["rows_fully_correct"] == 1
    assert score_line_items(true, [dict(true[0], line_amount="8.00")])["rows_fully_correct"] == 0


def test_f1_edges():
    assert f1(0, 0, 0) == (1.0, 1.0, 1.0)
    assert f1(0, 3, 0)[0] == 0.0
    p, r, f = f1(2, 4, 2)
    assert (p, r) == (0.5, 1.0) and abs(f - 2 / 3) < 1e-9
