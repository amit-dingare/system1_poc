"""Draw every table in MEDIUM_DRAFT.md as a PNG (Medium's editor has no tables).

The draft is the only source: edit a table there, rerun, and its image follows.
    python -m bench.table_images        -> medium_tables/*.png
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "medium_tables"
INK, INK2, GRID, HEAD = "#191919", "#666666", "#e6e6e6", "#f5f5f5"  # same as bench/cost_chart.py
W, DPI, FS = 8.0, 200, 11  # inches; Medium shows images about 700 px wide
PAD, LINE, VPAD = 0.12, 0.215, 0.11  # inches: cell side padding, line height, cell top/bottom padding

# header's first cells -> file name, title, note, relative column widths (None = fit to content)
SPECS = {
    ("Model (text unless noted)",): ("1_header_fields", "Header fields: share of documents with every field right",
                                     "* DocILE is a 100-document test subset. Higher is better.", None),
    ("Model", "Discount applied?"): ("2_audit_decisions", "Audit decisions: share of questions answered right",
                    "150 synthetic test items per question. Higher is better.", None),
    ("Model", "Macro-F1 [95% interval]"): ("3_sorting_documents", "Sorting scanned pages into 16 document types",
                                          "800 test pages. Macro-F1 counts every type equally; higher is better. local = no API cost.", None),
    ("Model", "Header extraction, $ per 1,000 docs"): ("4_api_cost", "API cost by task, at list price", "", None),
    ("Item",): ("5_project_cost", "What the whole experiment cost", "", None),
    ("Task",): ("6_key_findings", "Key findings: outcome and best strategy by task", "", (0.19, 0.41, 0.40)),
}


def tables(md: str) -> list[list[list[str]]]:
    out, cur = [], []
    for line in md.splitlines() + [""]:
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            assert all(re.fullmatch(r":?-+:?", c) for c in cur[1]), "second row must be the separator"
            assert len({len(r) for r in cur}) == 1, "every row needs the same number of cells"
            out.append([cur[0], *cur[2:]])
            cur = []
    return out


def draw(rows: list[list[str]], title: str, note: str, shares, path: Path) -> None:
    fig = plt.figure(figsize=(W, 2), dpi=DPI)
    rend = fig.canvas.get_renderer()

    def width(s: str, bold: bool) -> float:
        t = fig.text(0, 0, s, fontsize=FS, fontweight="bold" if bold else "normal", parse_math=False)
        w = t.get_window_extent(rend).width / DPI
        t.remove()
        return w

    def wrap(s: str, bold: bool, room: float) -> list[str]:
        lines, cur = [], ""
        for word in s.split():
            if cur and width(f"{cur} {word}", bold) > room:
                lines.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip()
        return [*lines, cur]

    cells = [[(c.strip("*") if c.startswith("**") else c, i == 0 or c.startswith("**")) for c in r]
             for i, r in enumerate(rows)]
    n = len(rows[0])
    if shares:
        cols = [W * s for s in shares]
    else:  # room for the longest word and the body text; the first column takes what is left
        need = [max([width(w, True) for w in cells[0][j][0].split()] + [width(*r[j]) for r in cells[1:]]) + 2 * PAD
                for j in range(1, n)]
        spare = W - sum(need)
        first = min(max(width(*r[0]) for r in cells) + 2 * PAD, max(spare, W * 0.3))
        extra = max(0.0, W - sum(need) - first) / (n - 1)
        cols = [W - sum(need) - extra * (n - 1), *[x + extra for x in need]]
    text = [[wrap(s, b, cols[j] - 2 * PAD) for j, (s, b) in enumerate(r)] for r in cells]
    heights = [max(map(len, r)) * LINE + 2 * VPAD for r in text]
    top, bottom = 0.5, 0.36 if note else 0.08
    H = top + sum(heights) + bottom
    fig.set_size_inches(W, H)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.text(PAD, 0.25, title, fontsize=13.5, fontweight="bold", color=INK, va="center", parse_math=False)
    y = top
    for i, r in enumerate(text):
        if i == 0:
            ax.axhspan(y, y + heights[0], color=HEAD, lw=0)
        x = 0.0
        for j, lines in enumerate(r):
            right = not shares and j > 0  # numbers line up on the right; prose on the left
            y0 = y + (heights[i] - len(lines) * LINE) / 2 if not shares else y + VPAD
            for k, s in enumerate(lines):
                ax.text(x + cols[j] - PAD if right else x + PAD, y0 + (k + 0.5) * LINE, s, fontsize=FS, color=INK,
                        fontweight="bold" if cells[i][j][1] else "normal", ha="right" if right else "left",
                        va="center_baseline", parse_math=False)
            x += cols[j]
        y += heights[i]
        ax.plot([0, W], [y, y], color=INK2 if i == 0 else GRID, lw=1)
    if note:
        ax.text(PAD, H - 0.18, note, fontsize=9, color=INK2, va="center", parse_math=False)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    OUT.mkdir(exist_ok=True)
    for t in tables((ROOT / "MEDIUM_DRAFT.md").read_text(encoding="utf-8")):
        spec = next((v for k, v in SPECS.items() if tuple(t[0][:len(k)]) == k), None)
        if spec is None:
            raise SystemExit(f"no image spec for the table starting {t[0][:2]}")
        name, title, note, shares = spec
        draw(t, title, note, shares, OUT / f"{name}.png")
        print("wrote", f"medium_tables/{name}.png", f"({len(t) - 1} rows)")


if __name__ == "__main__":
    main()
