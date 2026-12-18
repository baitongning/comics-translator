"""Classify text blocks as bubble / caption / sfx / art by looking at their surroundings."""

from __future__ import annotations

import numpy as np

from ..models import TextBlock
from .grouping import median_line_height


def _local_line_bg(gray: np.ndarray, block: TextBlock, block_h: float) -> np.ndarray:
    """Sample background pixels tightly around each TextLine (avoids dark union-bbox corners)."""
    h_img, w_img = gray.shape[:2]
    pad = max(4, int(0.28 * block_h))
    x0, y0, x1, y1 = block.bbox
    ex0, ey0 = max(0, x0 - pad), max(0, y0 - pad)
    ex1, ey1 = min(w_img, x1 + pad), min(h_img, y1 + pad)
    region = gray[ey0:ey1, ex0:ex1]

    near = np.zeros(region.shape, dtype=bool)
    inside = np.zeros(region.shape, dtype=bool)
    for ln in block.lines:
        nx0, ny0 = max(0, ln.x0 - pad - ex0), max(0, ln.y0 - pad - ey0)
        nx1, ny1 = min(region.shape[1], ln.x1 + pad - ex0), min(region.shape[0], ln.y1 + pad - ey0)
        near[ny0:ny1, nx0:nx1] = True
        ix0, iy0 = max(0, ln.x0 - 1 - ex0), max(0, ln.y0 - 1 - ey0)
        ix1, iy1 = min(region.shape[1], ln.x1 + 1 - ex0), min(region.shape[0], ln.y1 + 1 - ey0)
        inside[iy0:iy1, ix0:ix1] = True

    return region[near & ~inside]


def classify_block(gray: np.ndarray, block: TextBlock, page_median_h: float) -> str:
    block_h = median_line_height(block.lines)
    if page_median_h > 0 and block_h > 2.2 * page_median_h and len(block.lines) <= 2:
        return "sfx"

    ring = _local_line_bg(gray, block, block_h)
    if ring.size < 20:
        return "art"

    med = float(np.median(ring))
    bright_white = float((ring >= 210).mean())
    # White speech bubbles often sit right against a black outline or panel frame:
    # if most pixels closely surrounding the lines are pure white, it is a bubble.
    if med >= 210 and bright_white >= 0.65:
        return "bubble"

    uniform_frac = float((np.abs(ring.astype(np.int16) - med) < 22).mean())
    if ring.std() < 25 or uniform_frac > 0.78:
        return "bubble" if med > 185 else "caption"
    return "art"


def classify_blocks(gray: np.ndarray, blocks: list[TextBlock]) -> None:
    all_lines = [ln for b in blocks for ln in b.lines]
    page_h = median_line_height(all_lines)
    for b in blocks:
        b.type = classify_block(gray, b, page_h)
