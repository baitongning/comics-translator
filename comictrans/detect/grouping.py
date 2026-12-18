"""Group OCR text lines into text blocks (one block ~ one bubble / caption / sfx).

Pure Python when `gray` is omitted; when a grayscale image is provided, lines
separated by dark bubble outlines or figure-8 pinch necks are never merged.
"""

from __future__ import annotations

from statistics import median
from typing import Any

from ..models import TextBlock, TextLine


def _line_bg(gray: Any, ln: TextLine) -> float:
    H, W = gray.shape[:2]
    pad = max(2, ln.height // 5)
    x0, y0 = max(0, ln.x0 - pad), max(0, ln.y0 - pad)
    x1, y1 = min(W, ln.x1 + pad), min(H, ln.y1 + pad)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return 255.0
    # Top/bottom/left/right perimeter pixels reflect the line's background.
    border = []
    if crop.shape[0] >= 1:
        border.extend(crop[0].tolist())
        border.extend(crop[-1].tolist())
    if crop.shape[1] >= 1:
        border.extend(crop[:, 0].tolist())
        border.extend(crop[:, -1].tolist())
    border.sort()
    # 75th percentile avoids being dragged down by occasional text touches on the border.
    return float(border[int(len(border) * 0.75)]) if border else 255.0


def _separated_by_border(gray: Any, a: TextLine, b: TextLine) -> bool:
    """Return True if a dark border / background separates lines `a` and `b`."""
    if gray is None:
        return False
    H, W = gray.shape[:2]
    bg_a = _line_bg(gray, a)
    bg_b = _line_bg(gray, b)
    if abs(bg_a - bg_b) > 65:
        return True

    bg = min(bg_a, bg_b)
    if bg < 150:
        # Dark caption / artwork: only block merging if there is a bright dividing line.
        return False
    dark_thr = max(100.0, bg - 65.0)

    # Stacked vertically: inspect the horizontal overlap corridor between them.
    top, bot = (a, b) if a.cy <= b.cy else (b, a)
    gap_y = bot.y0 - top.y1
    if gap_y >= 2:
        ov_x0 = max(0, max(top.x0, bot.x0))
        ov_x1 = min(W, min(top.x1, bot.x1))
        if ov_x1 - ov_x0 < 6:
            cx = int((top.cx + bot.cx) / 2)
            half = max(4, min(top.width, bot.width) // 4)
            ov_x0, ov_x1 = max(0, cx - half), min(W, cx + half)
        if ov_x1 <= ov_x0:
            return False
        # Skip 1px at top/bottom when gap is tall enough so ascenders/descenders don't trigger.
        trim = 1 if gap_y >= 5 else 0
        gy0 = max(0, top.y1 + trim)
        gy1 = min(H, bot.y0 - trim)
        if gy1 > gy0:
            strip = gray[gy0:gy1, ov_x0:ov_x1]
            # Inside a single convex bubble, every row between two lines is uniformly bright.
            # Between two stacked bubbles (or at a figure-8 neck), dark outline pixels invade.
            dark_fracs = (strip < dark_thr).mean(axis=1)
            if float(dark_fracs.max()) >= 0.15:
                return True
        return False

    # Same row (side-by-side fragments): inspect the vertical corridor between them.
    left, right = (a, b) if a.cx <= b.cx else (b, a)
    gap_x = right.x0 - left.x1
    if gap_x >= 2:
        ov_y0 = max(0, max(left.y0, right.y0))
        ov_y1 = min(H, min(left.y1, right.y1))
        if ov_y1 - ov_y0 >= 4:
            trim = 1 if gap_x >= 5 else 0
            gx0, gx1 = max(0, left.x1 + trim), min(W, right.x0 - trim)
            if gx1 > gx0:
                strip = gray[ov_y0:ov_y1, gx0:gx1]
                dark_fracs = (strip < dark_thr).mean(axis=0)
                if float(dark_fracs.max()) >= 0.35:
                    return True
                # Side-by-side twin connected bubbles share a narrow white bridge in the middle
                # but have a deep dark V-notch directly above or below the bridge while both
                # left and right bubbles remain bright at that same vertical coordinate.
                h = max(1, int((left.height + right.height) / 2))
                wy0 = max(0, ov_y0 - int(2.5 * h))
                wy1 = min(H, ov_y1 + int(2.5 * h))
                lx0, lx1 = max(0, left.x0), min(W, left.x1)
                rx0, rx1 = max(0, right.x0), min(W, right.x1)
                if lx1 > lx0 and rx1 > rx0:
                    for y in range(wy0, wy1, 2):
                        if float((gray[y, gx0:gx1] < dark_thr).mean()) >= 0.35:
                            l_row = gray[y, lx0:lx1]
                            r_row = gray[y, rx0:rx1]
                            if float((l_row >= bg - 40).mean()) >= 0.5 and float((r_row >= bg - 40).mean()) >= 0.5:
                                return True
    return False


def _should_merge(a: TextLine, b: TextLine, gap_ratio: float, height_ratio: float, gray: Any = None) -> bool:
    hmin, hmax = min(a.height, b.height), max(a.height, b.height)
    if hmax / hmin > height_ratio:
        return False
    h = (a.height + b.height) / 2
    gap_y = max(a.y0, b.y0) - min(a.y1, b.y1)  # negative => vertical overlap
    ov_x = min(a.x1, b.x1) - max(a.x0, b.x0)  # positive => horizontal overlap

    geom_ok = False
    # Same row, split into several fragments by the OCR.
    if -gap_y > 0.5 * hmin:
        geom_ok = -ov_x < 0.75 * h
    # Stacked lines of the same paragraph.
    elif gap_y < gap_ratio * h:
        geom_ok = ov_x > 0 or abs(a.cx - b.cx) < h

    if not geom_ok:
        return False
    return not _separated_by_border(gray, a, b)


def group_lines(
    lines: list[TextLine],
    gap_ratio: float = 0.75,
    height_ratio: float = 1.8,
    gray: Any = None,
) -> list[list[TextLine]]:
    n = len(lines)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge(lines[i], lines[j], gap_ratio, height_ratio, gray=gray):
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


def build_blocks(
    lines: list[TextLine],
    gap_ratio: float = 0.75,
    height_ratio: float = 1.8,
    gray: Any = None,
) -> list[TextBlock]:
    blocks = []
    for i, g in enumerate(group_lines(lines, gap_ratio, height_ratio, gray=gray)):
        blocks.append(TextBlock(id=i, bbox=union_bbox(g), lines=g, src=assemble_text(g)))
    return blocks


def median_line_height(lines: list[TextLine]) -> float:
    return float(median(l.height for l in lines)) if lines else 0.0
