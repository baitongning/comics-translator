"""Estimate the original lettering style (size, colour, outline) of a block."""

from __future__ import annotations

import cv2
import numpy as np

from ..inpaint.mask import block_mask
from ..models import Style, TextBlock


def to_hex(c) -> str:
    """BGR array -> '#rrggbb'."""
    b, g, r = (int(round(float(v))) for v in c)
    return f"#{r:02x}{g:02x}{b:02x}"


def _lum(c) -> float:
    b, g, r = (float(v) for v in c)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _kmeans2(px: np.ndarray, iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    px = px.astype(np.float32)
    lum = px.mean(axis=1)
    centers = np.stack([px[lum.argmin()], px[lum.argmax()]])
    labels = np.zeros(len(px), dtype=np.int64)
    for _ in range(iters):
        d = ((px[:, None, :] - centers[None]) ** 2).sum(-1)
        labels = d.argmin(axis=1)
        for k in range(2):
            if (labels == k).any():
                centers[k] = px[labels == k].mean(axis=0)
    return centers, labels


def _contrast(c) -> tuple[int, int, int]:
    return (255, 255, 255) if _lum(c) < 128 else (0, 0, 0)


def estimate_style(img_bgr: np.ndarray, block: TextBlock, match_style: bool = True) -> Style:
    heights = sorted(ln.height for ln in block.lines) or [24]
    font_size = max(8, int(heights[len(heights) // 2] * 0.9))
    decorative = block.type in ("art", "sfx")

    if not match_style:
        if decorative:
            return Style("#000000", "#ffffff", max(2, font_size // 10), font_size)
        return Style("#000000", None, 0, font_size)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bm = block_mask(gray, block, pad=max(6, font_size // 2))
    h, w = bm.shape
    crop = img_bgr[bm.y0:bm.y0 + h, bm.x0:bm.x0 + w]
    text_m = bm.raw > 0
    bg_m = cv2.dilate(bm.dilated, np.ones((5, 5), np.uint8)) == 0
    bg = np.median(crop[bg_m], axis=0) if bg_m.any() else np.array([255, 255, 255])
    px = crop[text_m]
    if len(px) < 10:
        c = _contrast(bg)
        return Style(to_hex(c), None, 0, font_size)

    rng = np.random.default_rng(0)
    if len(px) > 5000:
        idx = rng.choice(len(px), 5000, replace=False)
        sample = px[idx]
    else:
        sample = px
    centers, labels = _kmeans2(sample)
    sizes = np.bincount(labels, minlength=2) / len(labels)
    dist_bg = [float(np.linalg.norm(c - bg)) for c in centers]
    main = int(np.argmax(dist_bg))
    color = centers[main]

    stroke_color = None
    stroke_width = 0
    if decorative:
        dist_cc = float(np.linalg.norm(centers[0] - centers[1]))
        lum_diff = abs(_lum(centers[0]) - _lum(centers[1]))
        if sizes.min() > 0.2 and dist_cc > 100 and lum_diff > 80 and min(dist_bg) > 60:
            # The cluster deeper inside the glyphs is the fill, the other one the outline.
            dt = cv2.distanceTransform(text_m.astype(np.uint8), cv2.DIST_L2, 3)[text_m]
            dt_sample = dt[idx] if len(px) > 5000 else dt
            depth = [float(dt_sample[labels == k].mean()) if (labels == k).any() else 0 for k in range(2)]
            fill = int(np.argmax(depth))
            color = centers[fill]
            stroke_color = to_hex(centers[1 - fill])
            stroke_width = max(1, round(font_size * 0.08))
        else:
            # Text on artwork: add a contrasting outline for readability.
            stroke_color = to_hex(_contrast(color))
            stroke_width = max(1, round(font_size * 0.08))

    return Style(to_hex(color), stroke_color, stroke_width, font_size)
