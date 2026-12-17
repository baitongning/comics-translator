"""Typeset translated text onto the cleaned page."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import RenderCfg
from ..models import PageData, TextBlock
from .layout import fit_text

log = logging.getLogger(__name__)


def expand_box(gray: np.ndarray, bbox: list[int], max_ratio: float = 0.5, tol: int = 25, step: int = 3) -> list[int]:
    """Grow bbox inside a (now empty) bubble while the added strips stay background-coloured."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in bbox)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return [x0, y0, x1, y1]
    bgv = float(np.median(gray[y0:y1, x0:x1]))
    lim_x, lim_y = int((x1 - x0) * max_ratio), int((y1 - y0) * max_ratio)
    ox0, oy0, ox1, oy1 = x0, y0, x1, y1

    def ok(strip: np.ndarray) -> bool:
        return strip.size > 0 and float((np.abs(strip.astype(np.int16) - bgv) <= tol).mean()) >= 0.98

    grown = True
    while grown:
        grown = False
        if x0 - step >= 0 and ox0 - (x0 - step) <= lim_x and ok(gray[y0:y1, x0 - step:x0]):
            x0 -= step
            grown = True
        if x1 + step <= W and (x1 + step) - ox1 <= lim_x and ok(gray[y0:y1, x1:x1 + step]):
            x1 += step
            grown = True
        if y0 - step >= 0 and oy0 - (y0 - step) <= lim_y and ok(gray[y0 - step:y0, x0:x1]):
            y0 -= step
            grown = True
        if y1 + step <= H and (y1 + step) - oy1 <= lim_y and ok(gray[y1:y1 + step, x0:x1]):
            y1 += step
            grown = True
    return [x0, y0, x1, y1]


def _hex_to_rgb(h: str | None, default=(0, 0, 0)) -> tuple[int, int, int]:
    if not h:
        return default
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _sfx_angle(b: TextBlock) -> float:
    """Estimated tilt angle (degrees, PIL CCW convention) for single-line SFX."""
    if b.type != "sfx" or len(b.lines) != 1 or not b.lines[0].polygon or len(b.lines[0].polygon) < 4:
        return 0.0
    pts = b.lines[0].polygon
    edges = [(pts[(i + 1) % 4][0] - pts[i][0], pts[(i + 1) % 4][1] - pts[i][1]) for i in range(4)]
    dx, dy = max(edges, key=lambda e: e[0] * e[0] + e[1] * e[1])
    if dx < 0:
        dx, dy = -dx, -dy
    if dx == 0:
        return 0.0
    angle = -math.degrees(math.atan2(dy, dx))
    return angle if 5.0 <= abs(angle) <= 45.0 else 0.0


class Renderer:
    def __init__(self, cfg: RenderCfg):
        self.cfg = cfg
        self.font_dir = Path(cfg.font_dir)

    @lru_cache(maxsize=256)
    def font(self, name: str, size: int) -> ImageFont.FreeTypeFont:
        path = Path(name)
        if not path.is_absolute():
            path = self.font_dir / name
        return ImageFont.truetype(str(path), size)

    def render_page(self, clean_bgr: np.ndarray, page: PageData) -> Image.Image:
        img = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
        for b in page.blocks:
            if b.skip or not b.zh.strip():
                continue
            try:
                self._render_block(img, draw, gray, b)
            except Exception as e:  # never lose a whole page because of one block
                log.warning("Failed to render block %d (%r): %s", b.id, b.zh, e)
        return img

    def _box_for(self, gray: np.ndarray, b: TextBlock) -> list[int]:
        if b.render_box:
            return list(b.render_box)
        x0, y0, x1, y1 = b.bbox
        if self.cfg.expand_bubble and b.type in ("bubble", "caption"):
            x0, y0, x1, y1 = expand_box(gray, b.bbox)
            m = 2
            return [x0 + m, y0 + m, x1 - m, y1 - m]
        # Text on art / sfx: allow a little extra room.
        H, W = gray.shape[:2]
        ex, ey = int((x1 - x0) * 0.1), int((y1 - y0) * 0.15)
        return [max(0, x0 - ex), max(0, y0 - ey), min(W, x1 + ex), min(H, y1 + ey)]

    def _render_block(self, img: Image.Image, draw: ImageDraw.ImageDraw, gray: np.ndarray, b: TextBlock) -> None:
        cfg = self.cfg
        x0, y0, x1, y1 = self._box_for(gray, b)
        box_w, box_h = max(1, x1 - x0), max(1, y1 - y0)
        font_name = cfg.sfx_font if b.type == "sfx" else cfg.font
        if b.type == "sfx":
            max_size = max(cfg.min_font_size, int(box_h * 0.95))
        else:
            max_size = max(cfg.min_font_size, int(b.style.font_size * cfg.max_font_scale))

        stroke_ratio = (b.style.stroke_width / max(1, b.style.font_size)) if b.style.stroke_color else 0.0

        def stroke_at(size: int) -> int:
            return max(1, round(size * stroke_ratio)) if stroke_ratio else 0

        def measure_at(size: int):
            f = self.font(font_name, size)
            s = stroke_at(size)
            return lambda t: f.getlength(t) + 2 * s

        size, lines, fits = fit_text(
            b.zh.strip(), box_w, box_h, measure_at, max_size, cfg.min_font_size, cfg.line_spacing
        )
        if not fits:
            log.debug("Block %d text overflows its box at min size", b.id)
        font = self.font(font_name, size)
        stroke = stroke_at(size)
        fill = _hex_to_rgb(b.style.color)
        stroke_fill = _hex_to_rgb(b.style.stroke_color, (255, 255, 255)) if stroke else None

        line_h = size * cfg.line_spacing
        total_h = line_h * len(lines)
        cx = (x0 + x1) / 2
        cy_mid = (y0 + y1) / 2

        angle = _sfx_angle(b)
        if angle:
            pad = max(stroke * 2 + 8, int(size * 0.6))
            pw = int(max(font.getlength(l) for l in lines)) + 2 * pad
            ph = int(total_h) + 2 * pad
            patch = Image.new("RGBA", (max(1, pw), max(1, ph)), (0, 0, 0, 0))
            pdraw = ImageDraw.Draw(patch)
            top = ph / 2 - total_h / 2
            for i, line in enumerate(lines):
                pdraw.text(
                    (pw / 2, top + line_h * (i + 0.5)), line, font=font,
                    fill=(*fill, 255), anchor="mm",
                    stroke_width=stroke,
                    stroke_fill=(*stroke_fill, 255) if stroke_fill else None,
                )
            rotated = patch.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            img.paste(rotated, (int(round(cx - rotated.width / 2)), int(round(cy_mid - rotated.height / 2))), rotated)
            return

        top = cy_mid - total_h / 2
        for i, line in enumerate(lines):
            cy = top + line_h * (i + 0.5)
            draw.text(
                (cx, cy), line, font=font, fill=fill, anchor="mm",
                stroke_width=stroke, stroke_fill=stroke_fill,
            )
