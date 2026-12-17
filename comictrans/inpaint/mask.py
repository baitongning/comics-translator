"""Build text masks for a block (pixel-accurate strokes when possible)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..models import TextBlock


@dataclass
class BlockMask:
    x0: int
    y0: int
    raw: np.ndarray  # uint8 0/255, actual text pixels (best effort)
    dilated: np.ndarray  # uint8 0/255, area to erase

    @property
    def shape(self) -> tuple[int, int]:
        return self.raw.shape[:2]


def stroke_mask(gray_crop: np.ndarray) -> np.ndarray:
    """Pixels that differ from the crop's border (background) colour."""
    border = np.concatenate([gray_crop[0], gray_crop[-1], gray_crop[:, 0], gray_crop[:, -1]])
    bg = float(np.median(border))
    diff = np.abs(gray_crop.astype(np.int16) - bg).astype(np.uint8)
    thr, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(thr), 30.0)
    return (diff > thr).astype(np.uint8) * 255


def block_mask(gray: np.ndarray, block: TextBlock, pad: int = 8) -> BlockMask:
    h_img, w_img = gray.shape[:2]
    bx0, by0, bx1, by1 = block.bbox
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(w_img, bx1 + pad), min(h_img, by1 + pad)
    raw = np.zeros((y1 - y0, x1 - x0), np.uint8)
    coarse = np.zeros_like(raw)
    precise_ok = block.type in ("bubble", "caption")

    for ln in block.lines:
        e = max(2, int(ln.height * 0.12))
        lx0, ly0 = max(x0, ln.x0 - e), max(y0, ln.y0 - e)
        lx1, ly1 = min(x1, ln.x1 + e), min(y1, ln.y1 + e)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        sl = (slice(ly0 - y0, ly1 - y0), slice(lx0 - x0, lx1 - x0))
        crop = gray[ly0:ly1, lx0:lx1]
        sm = stroke_mask(crop) if min(crop.shape) >= 3 else np.full(crop.shape, 255, np.uint8)
        raw[sl] = np.maximum(raw[sl], sm)
        frac = float((sm > 0).mean())
        if precise_ok and 0.03 <= frac <= 0.6:
            coarse[sl] = np.maximum(coarse[sl], sm)
        else:
            coarse[sl] = 255

    hk = max(1, int(np.median([ln.height for ln in block.lines]) * 0.12)) if block.lines else 2
    k = 2 * hk + 1
    dilated = cv2.dilate(coarse, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return BlockMask(x0=x0, y0=y0, raw=raw, dilated=dilated)
