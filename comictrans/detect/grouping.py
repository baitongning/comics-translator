"""Group OCR text lines into text blocks (one block ~ one bubble / caption / sfx).

Pure Python, no numpy, so it can be unit tested anywhere.
"""

from __future__ import annotations

from statistics import median

from ..models import TextBlock, TextLine


def _should_merge(a: TextLine, b: TextLine, gap_ratio: float, height_ratio: float) -> bool:
    hmin, hmax = min(a.height, b.height), max(a.height, b.height)
    if hmax / hmin > height_ratio:
        return False
    h = (a.height + b.height) / 2
    gap_y = max(a.y0, b.y0) - min(a.y1, b.y1)  # negative => vertical overlap
    ov_x = min(a.x1, b.x1) - max(a.x0, b.x0)  # positive => horizontal overlap

    # Same row, split into several fragments by the OCR.
    if -gap_y > 0.5 * hmin:
        return -ov_x < 1.2 * h
    # Stacked lines of the same paragraph.
    if gap_y < gap_ratio * h:
        return ov_x > 0 or abs(a.cx - b.cx) < h
    return False


def group_lines(lines: list[TextLine], gap_ratio: float = 0.9, height_ratio: float = 1.8) -> list[list[TextLine]]:
    n = len(lines)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge(lines[i], lines[j], gap_ratio, height_ratio):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[TextLine]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(lines[i])
    result = [sorted(g, key=lambda l: (l.cy, l.x0)) for g in groups.values()]
    result.sort(key=lambda g: (min(l.y0 for l in g), min(l.x0 for l in g)))
    return result


def _rows(lines: list[TextLine]) -> list[list[TextLine]]:
    rows: list[list[TextLine]] = []
    for ln in sorted(lines, key=lambda l: l.cy):
        if rows:
            last = rows[-1]
            row_cy = sum(l.cy for l in last) / len(last)
            row_h = sum(l.height for l in last) / len(last)
            if abs(ln.cy - row_cy) < 0.5 * min(row_h, ln.height):
                last.append(ln)
                continue
        rows.append([ln])
    return [sorted(r, key=lambda l: l.x0) for r in rows]


def assemble_text(lines: list[TextLine]) -> str:
    """Join lines of a block into one string, fixing hyphenated line breaks."""
    rows = [" ".join(l.text.strip() for l in r if l.text.strip()) for r in _rows(lines)]
    rows = [r for r in rows if r]
    if not rows:
        return ""
    text = rows[0]
    for nxt in rows[1:]:
        if (
            len(text) >= 2
            and text.endswith("-")
            and not text.endswith("--")
            and text[-2].isalpha()
            and nxt[:1].isalpha()
        ):
            text = text[:-1] + nxt
        else:
            text = text + " " + nxt
    return text


def union_bbox(lines: list[TextLine]) -> list[int]:
    return [
        min(l.x0 for l in lines),
        min(l.y0 for l in lines),
        max(l.x1 for l in lines),
        max(l.y1 for l in lines),
    ]


def build_blocks(lines: list[TextLine], gap_ratio: float = 0.9, height_ratio: float = 1.8) -> list[TextBlock]:
    blocks = []
    for i, g in enumerate(group_lines(lines, gap_ratio, height_ratio)):
        blocks.append(TextBlock(id=i, bbox=union_bbox(g), lines=g, src=assemble_text(g)))
    return blocks


def median_line_height(lines: list[TextLine]) -> float:
    return float(median(l.height for l in lines)) if lines else 0.0
