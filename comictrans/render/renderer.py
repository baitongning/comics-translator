"""Typeset translated text onto the cleaned page."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import RenderCfg
from ..models import PageData, TextBlock
from .layout import fit_text, wrap_balanced

log = logging.getLogger(__name__)


@dataclass
class SafeBubble:
    rx0: int
    ry0: int
    mask: np.ndarray  # uint8 0/1 inside the eroded bubble interior
    row_x0: np.ndarray  # per-row left safe x (local ROI coords), -1 if empty
    row_x1: np.ndarray  # per-row right safe x (local ROI coords), -1 if empty
    y_min: int
    y_max: int
    cx: float
    cy: float
    max_w: int


def extract_bubble_safe_mask(gray: np.ndarray, bbox: list[int], tol: int = 20) -> SafeBubble | None:
    """Flood-fill the cleaned bubble interior and erode inward for safe oval typesetting."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in bbox)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return None

    bg = float(np.median(gray[y0:y1, x0:x1]))
    pad_x = max(60, int(bw * 1.2))
    pad_y = max(60, int(bh * 1.2))
    rx0, ry0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    rx1, ry1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
    roi = gray[ry0:ry1, rx0:rx1]

    similar = (np.abs(roi.astype(np.int16) - bg) <= tol).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(similar, connectivity=4)
    if num_labels <= 1:
        return None

    # Find the connected component with the largest overlap with the original text bbox.
    lx0, ly0, lx1, ly1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0
    inner = labels[ly0:ly1, lx0:lx1]
    counts = np.bincount(inner.ravel(), minlength=num_labels)
    counts[0] = 0
    best = int(counts.argmax())
    if best == 0 or counts[best] == 0:
        return None

    comp = (labels == best).astype(np.uint8)
    # Leak guard: if the component flooded out into a borderless page background, abort.
    touches = int(comp[0, :].any()) + int(comp[-1, :].any()) + int(comp[:, 0].any()) + int(comp[:, -1].any())
    if touches >= 3 or int(comp.sum()) > max(bw * bh * 9, 40000):
        return None

    ys, xs = np.nonzero(comp)
    cw, ch = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)

    # Erode inward to keep text comfortably away from the bubble outline AND prune thin tails / necks.
    margin = max(6, min(22, int(min(cw, ch) * 0.08)))
    margin = min(margin, max(2, min(cw, ch) // 5))
    k = 2 * margin + 1
    eroded = cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if not eroded.any():
        return None

    # Constrain to a reasonable neighborhood of bbox so wide-necked twin bubbles don't merge.
    lim_x = max(int(bw * 0.85), 48)
    lim_y = max(int(bh * 0.85), 40)
    clamped = np.zeros_like(eroded)
    cy0, cy1 = max(0, ly0 - lim_y), min(eroded.shape[0], ly1 + lim_y)
    cx0, cx1 = max(0, lx0 - lim_x), min(eroded.shape[1], lx1 + lim_x)
    clamped[cy0:cy1, cx0:cx1] = eroded[cy0:cy1, cx0:cx1]

    n2, lab2 = cv2.connectedComponents(clamped, connectivity=4)
    if n2 <= 1:
        return None
    inner2 = lab2[ly0:ly1, lx0:lx1]
    c2 = np.bincount(inner2.ravel(), minlength=n2)
    c2[0] = 0
    best2 = int(c2.argmax())
    if best2 == 0 or c2[best2] == 0:
        # Fallback: pick component closest to bbox center.
        bcx, bcy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
        best2 = min(
            range(1, n2),
            key=lambda i: float(((np.nonzero(lab2 == i)[1].mean() - bcx) ** 2 + (np.nonzero(lab2 == i)[0].mean() - bcy) ** 2)),
        )
    safe = (lab2 == best2).astype(np.uint8)
    sy, sx = np.nonzero(safe)
    if len(sy) < 20:
        return None

    h_roi = safe.shape[0]
    row_x0 = np.full(h_roi, -1, dtype=np.int32)
    row_x1 = np.full(h_roi, -1, dtype=np.int32)
    y_min, y_max = int(sy.min()), int(sy.max())
    for r in range(y_min, y_max + 1):
        row = safe[r]
        if not row.any():
            continue
        # Longest contiguous horizontal run on row r (safe even for notched/concave bubbles).
        diff = np.diff(np.concatenate(([0], row, [0])))
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0]
        best_run = int(np.argmax(ends - starts))
        row_x0[r] = int(starts[best_run])
        row_x1[r] = int(ends[best_run])
    widths = row_x1[y_min:y_max + 1] - row_x0[y_min:y_max + 1]
    valid = widths[row_x0[y_min:y_max + 1] >= 0]
    max_w = int(valid.max()) if valid.size else 0
    if max_w < 10 or (y_max - y_min + 1) < 10:
        return None

    return SafeBubble(
        rx0=rx0,
        ry0=ry0,
        mask=safe,
        row_x0=row_x0,
        row_x1=row_x1,
        y_min=y_min,
        y_max=y_max,
        cx=float(sx.mean()),
        cy=(y_min + y_max) / 2.0,
        max_w=max_w,
    )


def expand_box(gray: np.ndarray, bbox: list[int], max_ratio: float = 0.35, tol: int = 18, step: int = 3) -> list[int]:
    """Conservative rectangular fallback when bubble flood-fill isn't applicable."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in bbox)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return [x0, y0, x1, y1]
    bgv = float(np.median(gray[y0:y1, x0:x1]))
    lim_x, lim_y = int((x1 - x0) * max_ratio), int((y1 - y0) * max_ratio)
    ox0, oy0, ox1, oy1 = x0, y0, x1, y1

    def ok(strip: np.ndarray) -> bool:
        return strip.size > 0 and float((np.abs(strip.astype(np.int16) - bgv) <= tol).mean()) >= 0.995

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


def _place_in_bubble(
    sb: SafeBubble,
    lines: list[str],
    size: int,
    measure,
    line_spacing: float,
) -> list[tuple[float, float, str]] | None:
    """Check whether every line fits the oval's exact safe width at its vertical band."""
    if not lines:
        return None
    line_h = size * line_spacing
    total_h = line_h * len(lines)
    top = sb.cy - total_h / 2.0
    if top < sb.y_min - 1 or top + total_h > sb.y_max + 1:
        return None

    placed: list[tuple[float, float, str]] = []
    for i, line in enumerate(lines):
        lw = measure(line)
        l_top = top + line_h * i
        # Check the actual glyph vertical span (slightly inside line_h).
        r0 = max(sb.y_min, int(math.floor(l_top + 0.08 * size)))
        r1 = min(sb.y_max, int(math.ceil(l_top + 0.95 * size)))
        if r1 < r0:
            r0 = r1 = min(max(int(round(l_top + line_h * 0.5)), sb.y_min), sb.y_max)
        seg_x0 = sb.row_x0[r0:r1 + 1]
        seg_x1 = sb.row_x1[r0:r1 + 1]
        if (seg_x0 < 0).any():
            return None
        lx = int(seg_x0.max())
        rx = int(seg_x1.min())
        if lw > rx - lx:
            return None
        # Keep lines aligned on the bubble center whenever possible, nudging only for lopsided curves.
        cx = min(max(sb.cx, lx + lw / 2.0), rx - lw / 2.0)
        placed.append((sb.rx0 + cx, sb.ry0 + l_top + line_h * 0.5, line))
    return placed


def fit_text_in_bubble(
    text: str,
    sb: SafeBubble,
    measure_at,
    max_size: int,
    min_size: int,
    line_spacing: float = 1.15,
) -> tuple[int, list[tuple[float, float, str]], bool]:
    """Largest font size whose balanced lines fit strictly inside `sb` row-by-row."""
    lo, hi = min_size, max(min_size, max_size)
    best: tuple[int, list[tuple[float, float, str]]] | None = None
    ratios = (1.0, 0.88, 0.76, 0.64)

    while lo <= hi:
        mid = (lo + hi) // 2
        m = measure_at(mid)
        found = None
        for r in ratios:
            lines = wrap_balanced(text, max(1.0, sb.max_w * r), m)
            placed = _place_in_bubble(sb, lines, mid, m, line_spacing)
            if placed is not None:
                found = placed
                break
        if found is not None:
            best = (mid, found)
            lo = mid + 1
        else:
            hi = mid - 1

    if best is not None:
        return best[0], best[1], True

    # Overflow fallback at min_size: center inside the bubble.
    m = measure_at(min_size)
    lines = wrap_balanced(text, max(1.0, sb.max_w * 0.88), m)
    line_h = min_size * line_spacing
    top = sb.ry0 + sb.cy - line_h * len(lines) / 2.0
    placed = [(sb.rx0 + sb.cx, top + line_h * (i + 0.5), ln) for i, ln in enumerate(lines)]
    return min_size, placed, False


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


def _glyph_sig(font: ImageFont.FreeTypeFont, ch: str) -> tuple[tuple[int, int], bytes]:
    m = font.getmask(ch)
    return m.size, bytes(m)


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

    @lru_cache(maxsize=1024)
    def _has_glyph(self, font_name: str, ch: str) -> bool:
        try:
            f = self.font(font_name, 32)
            sig = _glyph_sig(f, ch)
            if sig[0][0] == 0 or sig[0][1] == 0:
                return False
            return sig != _glyph_sig(f, "\uffff")
        except Exception:
            return True

    def _pick_font(self, b: TextBlock) -> str:
        if b.type != "sfx" or self.cfg.sfx_font == self.cfg.font:
            return self.cfg.font
        # Fall back to the main CJK font if the SFX font lacks any character (prevents tofu boxes).
        for ch in set(b.zh):
            if ch.isspace():
                continue
            if not self._has_glyph(self.cfg.sfx_font, ch):
                log.debug("SFX font %s missing glyph %r -> using %s", self.cfg.sfx_font, ch, self.cfg.font)
                return self.cfg.font
        return self.cfg.sfx_font

    def render_page(self, clean_bgr: np.ndarray, page: PageData) -> Image.Image:
        img = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)

        bubble_sizes = sorted(
            b.style.font_size for b in page.blocks if b.type == "bubble" and not b.skip and b.zh.strip()
        )
        page_bubble_size = bubble_sizes[len(bubble_sizes) // 2] if bubble_sizes else 0

        for b in page.blocks:
            if b.skip or not b.zh.strip():
                continue
            try:
                self._render_block(img, draw, gray, b, page_bubble_size)
            except Exception as e:  # never lose a whole page because of one block
                log.warning("Failed to render block %d (%r): %s", b.id, b.zh, e)
        return img

    def _box_for(self, gray: np.ndarray, b: TextBlock) -> list[int]:
        if b.render_box:
            return list(b.render_box)
        x0, y0, x1, y1 = b.bbox
        if self.cfg.expand_bubble and b.type in ("bubble", "caption"):
            x0, y0, x1, y1 = expand_box(gray, b.bbox)
            w, h = x1 - x0, y1 - y0
            mx = min(max(4, int(w * 0.06)), w // 6)
            my = min(max(4, int(h * 0.06)), h // 6)
            return [x0 + mx, y0 + my, x1 - mx, y1 - my]
        # Text on art / sfx: allow a little extra room.
        H, W = gray.shape[:2]
        ex, ey = int((x1 - x0) * 0.1), int((y1 - y0) * 0.15)
        return [max(0, x0 - ex), max(0, y0 - ey), min(W, x1 + ex), min(H, y1 + ey)]

    def _render_block(
        self,
        img: Image.Image,
        draw: ImageDraw.ImageDraw,
        gray: np.ndarray,
        b: TextBlock,
        page_bubble_size: int,
    ) -> None:
        cfg = self.cfg
        font_name = self._pick_font(b)
        stroke_ratio = (b.style.stroke_width / max(1, b.style.font_size)) if b.style.stroke_color else 0.0

        def stroke_at(size: int) -> int:
            return max(1, round(size * stroke_ratio)) if stroke_ratio else 0

        def measure_at(size: int):
            f = self.font(font_name, size)
            s = stroke_at(size)
            return lambda t: f.getlength(t) + 2 * s

        # Bubble blocks: use true flood-filled oval interior when no manual render_box override is set.
        sb = (
            extract_bubble_safe_mask(gray, b.bbox)
            if (cfg.expand_bubble and b.type == "bubble" and not b.render_box)
            else None
        )

        if sb is not None:
            ref_size = max(b.style.font_size, page_bubble_size) if page_bubble_size else b.style.font_size
            max_size = max(cfg.min_font_size, int(ref_size * cfg.max_font_scale))
            size, placed, fits = fit_text_in_bubble(
                b.zh.strip(), sb, measure_at, max_size, cfg.min_font_size, cfg.line_spacing
            )
            if not fits:
                log.debug("Block %d text overflows bubble at min size", b.id)
            font = self.font(font_name, size)
            stroke = stroke_at(size)
            fill = _hex_to_rgb(b.style.color)
            stroke_fill = _hex_to_rgb(b.style.stroke_color, (255, 255, 255)) if stroke else None
            for cx, cy, line in placed:
                draw.text(
                    (cx, cy), line, font=font, fill=fill, anchor="mm",
                    stroke_width=stroke, stroke_fill=stroke_fill,
                )
            return

        # Captions, SFX, art, manual render_box, or borderless bubbles: rectangular layout.
        x0, y0, x1, y1 = self._box_for(gray, b)
        box_w, box_h = max(1, x1 - x0), max(1, y1 - y0)
        if b.type == "sfx":
            max_size = max(cfg.min_font_size, int(box_h * 0.95))
        elif b.type == "bubble" and page_bubble_size:
            max_size = max(cfg.min_font_size, int(max(b.style.font_size, page_bubble_size) * cfg.max_font_scale))
        else:
            max_size = max(cfg.min_font_size, int(b.style.font_size * cfg.max_font_scale))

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
