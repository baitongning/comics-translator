"""Split tall (webtoon) images into overlapping tiles and merge OCR results."""

from __future__ import annotations

from ..models import TextLine


def make_tiles(height: int, tile_height: int, overlap: int) -> list[tuple[int, int]]:
    """Return [(y0, y1), ...] covering [0, height) with the given overlap."""
    if height <= int(tile_height * 1.25):
        return [(0, height)]
    step = max(1, tile_height - overlap)
    tiles = []
    y = 0
    while True:
        y1 = min(y + tile_height, height)
        tiles.append((y, y1))
        if y1 >= height:
            break
        y += step
    return tiles


def _area(b: list[int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a: list[int], b: list[int]) -> int:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def dedupe_lines(lines: list[TextLine], containment: float = 0.6) -> list[TextLine]:
    """Remove duplicates produced by overlapping tiles.

    A line is dropped if most of it lies inside an already kept line. Larger /
    longer / more confident lines are kept first, so truncated lines at tile
    borders lose against their complete counterpart.
    """
    order = sorted(lines, key=lambda l: (_area(l.bbox), len(l.text), l.conf), reverse=True)
    kept: list[TextLine] = []
    for ln in order:
        a = max(1, _area(ln.bbox))
        if any(_inter(ln.bbox, k.bbox) / min(a, max(1, _area(k.bbox))) > containment for k in kept):
            continue
        kept.append(ln)
    kept.sort(key=lambda l: (l.y0, l.x0))
    return kept
