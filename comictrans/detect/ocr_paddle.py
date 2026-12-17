"""PaddleOCR-based text line detector + recognizer (supports PaddleOCR 3.x and 2.x)."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from ..config import OcrCfg, WebtoonCfg
from ..models import TextLine
from .tiling import dedupe_lines, make_tiles

log = logging.getLogger(__name__)

_HAS_WORD = re.compile(r"[A-Za-z0-9]")


class PaddleDetector:
    def __init__(self, cfg: OcrCfg):
        from paddleocr import PaddleOCR

        self.cfg = cfg
        kwargs: dict[str, Any] = dict(
            lang=cfg.lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        if cfg.device:
            kwargs["device"] = cfg.device
        kwargs.update(cfg.extra)
        try:
            self.ocr = PaddleOCR(**kwargs)
            self.v3 = hasattr(self.ocr, "predict")
        except (TypeError, ValueError) as e:  # PaddleOCR 2.x signature
            log.info("Falling back to PaddleOCR 2.x API (%s)", e)
            self.ocr = PaddleOCR(lang=cfg.lang, use_angle_cls=False, show_log=False)
            self.v3 = False

    # -- raw OCR on a single image ---------------------------------------
    def _ocr(self, img: np.ndarray) -> list[TextLine]:
        out: list[TextLine] = []
        if self.v3:
            for res in self.ocr.predict(img):
                d = res
                try:
                    texts = d["rec_texts"]
                except (KeyError, TypeError):
                    d = res.json["res"]
                    texts = d["rec_texts"]
                scores = d["rec_scores"]
                polys = d.get("rec_polys")
                if polys is None:
                    polys = d.get("dt_polys")
                if polys is None:
                    polys = []
                for text, score, poly in zip(texts, scores, polys):
                    out.append(_make_line(poly, text, float(score)))
        else:
            res = self.ocr.ocr(img, cls=False)
            for page in res or []:
                for poly, (text, score) in page or []:
                    out.append(_make_line(poly, text, float(score)))
        return out

    # -- public API ---------------------------------------------------------
    def detect(self, img: np.ndarray, webtoon: WebtoonCfg) -> list[TextLine]:
        h = img.shape[0]
        tiles = make_tiles(h, webtoon.tile_height, webtoon.overlap)
        lines: list[TextLine] = []
        for y0, y1 in tiles:
            for ln in self._ocr(np.ascontiguousarray(img[y0:y1])):
                if y0:
                    ln.bbox = [ln.bbox[0], ln.bbox[1] + y0, ln.bbox[2], ln.bbox[3] + y0]
                    if ln.polygon:
                        ln.polygon = [[x, y + y0] for x, y in ln.polygon]
                lines.append(ln)
        lines = [
            ln for ln in lines
            if ln.conf >= self.cfg.min_confidence and _HAS_WORD.search(ln.text or "")
        ]
        if len(tiles) > 1:
            lines = dedupe_lines(lines)
        return lines


def _make_line(poly: Any, text: str, score: float) -> TextLine:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return TextLine(
        bbox=[int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))],
        text=str(text),
        conf=score,
        polygon=[[int(x), int(y)] for x, y in pts],
    )
