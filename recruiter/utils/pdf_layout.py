"""
Layout-aware text for one PDF page.

PyMuPDF's plain `page.get_text("text")` returns text blocks in the order the PDF draws them.
For most PDFs (Word, Google Docs, LaTeX exports) that IS the reading order, and their text is
returned unchanged. Design tools such as Canva draw blocks in arbitrary order, so linear
extraction interleaves the two columns of a two-column resume and pushes the contact block to
the end. Decorative headings are often letter-spaced ("J A M I I Y A  E V E N S"), so the name
never appears as a word.

page_text() repairs only those two problems, and only on pages that have them:
  1. Reading order: a page whose blocks jump back up the page more than a normal one- or
     two-column document does is re-ordered with a recursive XY-cut (top-to-bottom bands,
     left-to-right columns; side-by-side cells separated row by row, like a table, stay rows).
  2. Letter spacing: a line made of single letters separated by spaces is rebuilt from the
     character positions. A gap clearly wider than the letter tracking is a word break.
No text is ever dropped or added: only its order and letter spacing change. Icon-font glyphs
(Unicode private use area) are left as they are: some fonts put ligatures such as "fi" there too.
"""
from statistics import median
from typing import List, Optional, Sequence, Tuple

import pymupdf as fitz

# A page whose text blocks jump back UP the page more often than this is drawn out of reading
# order. Normal documents: 0 (one column), 1-2 (two columns, a sidebar, a header drawn last).
MAX_NATURAL_UPWARD_JUMPS = 2
UPWARD_JUMP_PT = 8.0       # how far above the previous block counts as a jump (about one line)
COLUMN_GUTTER_PT = 10.0    # minimum empty vertical strip between two columns
ROW_GAP_PT = 0.5           # minimum empty horizontal strip between two bands
TABLE_ROW_SHARE = 0.8      # share of row strips that are clean table rows that makes it a table
ROW_ALIGN_PT = 2.0         # cells whose tops are this close sit on the same row
MAX_SPANNER_SHARE = 0.15   # at most this share of blocks may cross a column gutter (headers, footers)

Box = Tuple[float, float, float, float]


# ---------------- Letter-spaced lines ----------------

def _is_letter_spaced(text: str) -> bool:
    """'J A M I I Y A E V E N S' -> True. Needs 4+ tokens, at least 90% of them single characters."""
    tokens = text.split()
    if len(tokens) < 4:
        return False
    singles = sum(1 for t in tokens if len(t) == 1 and t.isalnum())
    return singles / len(tokens) >= 0.9


def _rebuild_letter_spaced(chars: Sequence[dict]) -> str:
    """
    Rebuilds a letter-spaced line from character positions: the gaps between consecutive visible
    characters are the letter tracking, except at word breaks where the gap is clearly wider.
    """
    visible = [c for c in chars if c["c"].strip()]
    if len(visible) < 2:
        return "".join(c["c"] for c in visible)
    gaps = [b["bbox"][0] - a["bbox"][2] for a, b in zip(visible, visible[1:])]
    typical = median(gaps)
    size = median(c["bbox"][3] - c["bbox"][1] for c in visible) or 1.0
    threshold = max(typical * 1.5, typical + 0.15 * size)
    out = [visible[0]["c"]]
    for gap, ch in zip(gaps, visible[1:]):
        if gap > threshold:
            out.append(" ")
        out.append(ch["c"])
    return "".join(out)


def _line_text(line: dict) -> str:
    chars = [c for span in line["spans"] for c in span["chars"]]
    text = "".join(c["c"] for c in chars)
    if _is_letter_spaced(text):
        return _rebuild_letter_spaced(chars)
    return text


# ---------------- Reading order ----------------

def upward_jumps(boxes: Sequence[Box]) -> int:
    """How often the next block (in drawing order) starts clearly above the previous one."""
    return sum(1 for a, b in zip(boxes, boxes[1:]) if b[1] < a[1] - UPWARD_JUMP_PT)


def _split(items: List[int], boxes: Sequence[Box], lo: int, hi: int, min_gap: float) -> Optional[List[List[int]]]:
    """Splits items at empty strips along one axis (lo/hi = 0/2 for x, 1/3 for y). None if no strip."""
    order = sorted(items, key=lambda i: boxes[i][lo])
    groups, current, reach = [], [order[0]], boxes[order[0]][hi]
    for i in order[1:]:
        if boxes[i][lo] > reach + min_gap:
            groups.append(current)
            current = []
        current.append(i)
        reach = max(reach, boxes[i][hi])
    groups.append(current)
    return groups if len(groups) > 1 else None


def _table_like(columns: List[List[int]], bands: List[List[int]], boxes: Sequence[Box]) -> bool:
    """
    True when side-by-side groups are the cells of rows (a table, label/value list, title | date),
    not independent columns: almost every full-width row strip is one clean row, exactly one
    block per group with their tops level. Two real columns share empty strips only by
    coincidence, and what lies between such strips is a ragged mix of lines from each column.
    """
    column_of = {i: k for k, col in enumerate(columns) for i in col}

    def clean_row(band: List[int]) -> bool:
        cols = [column_of[i] for i in band]
        tops = [boxes[i][1] for i in band]
        return len(set(cols)) == len(cols) > 1 and max(tops) - min(tops) <= ROW_ALIGN_PT

    return sum(1 for band in bands if clean_row(band)) >= TABLE_ROW_SHARE * len(bands)


def _gutter_spanners(items: List[int], boxes: Sequence[Box]) -> Optional[List[int]]:
    """
    A column gutter that only a few blocks cross (a full-width header, a footer line): returns
    those crossing blocks, or None. Columns need at least two blocks fully on each side.
    """
    allowed = max(1, int(MAX_SPANNER_SHARE * len(items)))
    best = None
    for x in sorted({boxes[i][2] for i in items}):
        lo, hi = x, x + COLUMN_GUTTER_PT
        left = sum(1 for i in items if boxes[i][2] <= lo)
        right = sum(1 for i in items if boxes[i][0] >= hi)
        if left < 2 or right < 2:
            continue
        cross = [i for i in items if boxes[i][2] > lo and boxes[i][0] < hi]
        if cross and len(cross) <= allowed and (best is None or len(cross) < len(best)):
            best = cross
    return best


def _split_at_spanners(items: List[int], spanners: List[int], boxes: Sequence[Box]) -> List[List[int]]:
    """Sections between full-width blocks, top to bottom: [above], [spanner], [between], ..."""
    spanners = sorted(spanners, key=lambda i: boxes[i][1])
    rest = [i for i in items if i not in set(spanners)]
    sections: List[List[int]] = [[] for _ in range(len(spanners) + 1)]
    for i in rest:
        sections[sum(1 for s in spanners if boxes[s][1] <= boxes[i][1])].append(i)
    out: List[List[int]] = []
    for k, section in enumerate(sections):
        if section:
            out.append(section)
        if k < len(spanners):
            out.append([spanners[k]])
    return out


def _xy_cut(items: List[int], boxes: Sequence[Box]) -> List[int]:
    if len(items) <= 1:
        return list(items)
    columns = _split(items, boxes, 0, 2, COLUMN_GUTTER_PT)
    bands = _split(items, boxes, 1, 3, ROW_GAP_PT)
    if columns and not (bands and _table_like(columns, bands, boxes)):
        groups = columns            # real columns: read each one top to bottom, left column first
    elif not columns and (spanners := _gutter_spanners(items, boxes)):
        groups = _split_at_spanners(items, spanners, boxes)  # columns under / between full-width blocks
    elif bands:
        groups = bands              # bands: top to bottom
    else:
        return sorted(items, key=lambda i: (boxes[i][1], boxes[i][0]))
    if len(groups) == 1:            # no progress possible: keep top-to-bottom order
        return sorted(items, key=lambda i: (boxes[i][1], boxes[i][0]))
    return [i for g in groups for i in _xy_cut(g, boxes)]


def reading_order(boxes: Sequence[Box]) -> List[int]:
    """Indices of `boxes` in reading order."""
    return _xy_cut(list(range(len(boxes))), boxes)


# ---------------- Page text ----------------

def _column_units(lines: List[Tuple[str, Box]]) -> List[Tuple[List[str], Box]]:
    """
    Splits one text block into side-by-side pieces when its lines sit in separate columns
    (PDF writers sometimes put a left- and a right-column line into the same block).
    A block whose lines overlap horizontally stays one unit.
    """
    boxes = [bbox for _, bbox in lines]
    groups = _split(list(range(len(lines))), boxes, 0, 2, COLUMN_GUTTER_PT) or [list(range(len(lines)))]
    units = []
    for g in groups:
        g = sorted(g)  # keep the block's own line order inside each piece
        bbox = (min(boxes[i][0] for i in g), min(boxes[i][1] for i in g),
                max(boxes[i][2] for i in g), max(boxes[i][3] for i in g))
        units.append(([lines[i][0] for i in g], bbox))
    return units


def page_text(page: "fitz.Page") -> str:
    """Text of one page, in reading order, with letter-spaced headings rebuilt as words."""
    raw = page.get_text("rawdict", flags=fitz.TEXTFLAGS_TEXT)
    blocks, block_boxes, spaced = [], [], False
    for b in raw.get("blocks", []):
        if b.get("type") != 0:
            continue
        lines = []
        for line in b.get("lines", []):
            text = _line_text(line)
            spaced = spaced or text != "".join(c["c"] for s in line["spans"] for c in s["chars"])
            lines.append((text, tuple(line["bbox"])))
        if any(t.strip() for t, _ in lines):
            blocks.append(lines)
            block_boxes.append(tuple(b["bbox"]))

    scrambled = upward_jumps(block_boxes) > MAX_NATURAL_UPWARD_JUMPS
    if not scrambled and not spaced:
        return page.get_text("text")  # unchanged extraction for normally ordered pages
    if not scrambled:
        return "".join(t + "\n" for lines in blocks for t, _ in lines)
    units = [u for lines in blocks for u in _column_units(lines)]
    order = reading_order([bbox for _, bbox in units])
    return "".join(t + "\n" for i in order for t in units[i][0])
