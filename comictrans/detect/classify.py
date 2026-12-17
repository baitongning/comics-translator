"""Classify text blocks as bubble / caption / sfx / art by looking at their surroundings."""

from __future__ import annotations

import numpy as np

from ..models import TextBlock
from .grouping import median_line_height


def classify_block(gray: np.ndarray, block: TextBlock, page_median_h: float) -> str:
    h_img, w_img = gray.shape[:2]
    block_h = median_line_height(block.lines)
    if page_median_h > 0 and block_h > 2.2 * page_median_h and len(block.lines) <= 2:
        return "sfx"

    pad = max(3, int(0.35 * block_h))
    x0, y0, x1, y1 = block.bbox
    ex0, ey0 = max(0, x0 - pad), max(0, y0 - pad)
    ex1, ey1 = min(w_img, x1 + pad), min(h_img, y1 + pad)
    region = gray[ey0:ey1, ex0:ex1]
    keep = np.ones(region.shape, dtype=bool)
    for ln in block.lines:
        lx0, ly0 = max(0, ln.x0 - 2 - ex0), max(0, ln.y0 - 2 - ey0)
        lx1, ly1 = ln.x1 + 2 - ex0, ln.y1 + 2 - ey0
        keep[ly0:ly1, lx0:lx1] = False
    ring = region[keep]
    if ring.size < 20:
        return "art"

    med = float(np.median(ring))
    uniform_frac = float((np.abs(ring.astype(np.int16) - med) < 22).mean())
    if ring.std() < 25 or uniform_frac > 0.78:
        return "bubble" if med > 185 else "caption"
    return "art"


def classify_blocks(gray: np.ndarray, blocks: list[TextBlock]) -> None:
    all_lines = [ln for b in blocks for ln in b.lines]
    page_h = median_line_height(all_lines)
    for b in blocks:
        b.type = classify_block(gray, b, page_h)
