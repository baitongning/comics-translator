"""RapidOCR-based text line detector + recognizer (PP-OCRv5 / v4 via PyTorch or ONNX)."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..config import OcrCfg, WebtoonCfg
from ..models import TextLine
from .tiling import dedupe_lines, make_tiles

log = logging.getLogger(__name__)

_HAS_WORD = re.compile(r"[A-Za-z0-9]")


def _enum_lookup(enum_cls: Any, name: str) -> Any:
    key = name.upper()
    if hasattr(enum_cls, key):
        return getattr(enum_cls, key)
    for member in enum_cls:
        if str(member.value).lower() == name.lower():
            return member
    return name


class RapidDetector:
    """Runs PaddleOCR PP-OCRv5/v4 models through RapidOCR (no paddlepaddle needed)."""

    def __init__(self, cfg: OcrCfg):
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

        self.cfg = cfg
        use_cuda = False
        has_torch = False
        try:
            import torch

            has_torch = True
            use_cuda = cfg.device != "cpu" and torch.cuda.is_available()
        except Exception as e:
            log.warning("PyTorch unavailable (%s); RapidOCR will use ONNX Runtime.", e)

        rec_lang = _enum_lookup(LangRec, cfg.lang)
        base_params: dict[str, Any] = {
            "Global.use_cls": False,
            "Det.lang_type": LangDet.CH,  # PP-OCRv4/v5 multilingual detector
            "Det.model_type": ModelType.MOBILE,
            "Rec.model_type": ModelType.MOBILE,
        }
        cache_dir = os.environ.get("COMICTRANS_CACHE_DIR")
        if cache_dir:
            model_dir = Path(cache_dir) / "rapidocr"
            model_dir.mkdir(parents=True, exist_ok=True)
            base_params["Global.model_root_dir"] = str(model_dir)

        # Build ordered candidate configurations: prefer PyTorch GPU, then ONNX, PP-OCRv5 then v4.
        candidates: list[tuple[str, dict[str, Any]]] = []
        want_torch = cfg.engine in ("auto", "torch") and has_torch
        want_onnx = cfg.engine in ("auto", "onnxruntime")
        versions = [v for v in (getattr(OCRVersion, "PPOCRV5", None), getattr(OCRVersion, "PPOCRV4", None)) if v]

        if want_torch:
            for ver in versions:
                p = dict(base_params)
                p.update({
                    "Det.engine_type": EngineType.TORCH,
                    "Rec.engine_type": EngineType.TORCH,
                    "Det.ocr_version": ver,
                    "Rec.ocr_version": ver,
                    "Rec.lang_type": rec_lang,
                    "EngineConfig.torch.use_cuda": use_cuda,
                })
                candidates.append((f"torch/{ver.value}/{cfg.lang}", p))

        if want_onnx:
            for ver in versions:
                p = dict(base_params)
                p.update({
                    "Det.engine_type": EngineType.ONNXRUNTIME,
                    "Rec.engine_type": EngineType.ONNXRUNTIME,
                    "Det.ocr_version": ver,
                    "Rec.ocr_version": ver,
                    "Rec.lang_type": rec_lang,
                })
                candidates.append((f"onnxruntime/{ver.value}/{cfg.lang}", p))

        # Final fallback: RapidOCR defaults (multilingual CH+EN)
        candidates.append(("default", {"Global.use_cls": False}))

        last_err: Exception | None = None
        self.ocr = None
        for label, params in candidates:
            merged = dict(params)
            merged.update(cfg.extra)
            try:
                self.ocr = RapidOCR(params=merged)
                log.info("RapidOCR ready (%s, cuda=%s)", label, use_cuda if label.startswith("torch") else False)
                break
            except Exception as e:
                # Some RapidOCR versions don't accept Global.model_root_dir; retry once without it.
                if "Global.model_root_dir" in merged:
                    merged.pop("Global.model_root_dir", None)
                    try:
                        self.ocr = RapidOCR(params=merged)
                        log.info("RapidOCR ready (%s)", label)
                        break
                    except Exception as e2:
                        e = e2
                last_err = e
                log.debug("RapidOCR candidate %s unavailable: %s", label, e)

        if self.ocr is None:
            raise RuntimeError(f"Failed to initialize RapidOCR: {last_err}") from last_err

    def _ocr(self, img: np.ndarray) -> list[TextLine]:
        res = self.ocr(img, use_det=True, use_cls=False, use_rec=True)
        return _parse_rapid_output(res)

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


def _parse_rapid_output(res: Any) -> list[TextLine]:
    """Parse both RapidOCR 2.x/3.x RapidOCROutput and legacy (list, elapse) tuples."""
    if res is None:
        return []
    out: list[TextLine] = []
    if hasattr(res, "boxes"):
        boxes = res.boxes
        txts = res.txts or ()
        scores = res.scores or ()
        if boxes is None or len(boxes) == 0:
            return []
        for poly, text, score in zip(boxes, txts, scores):
            out.append(_make_line(poly, text, float(score)))
        return out
    # Legacy tuple: ([[poly, text, score], ...], elapse)
    rows = res[0] if isinstance(res, tuple) else res
    for row in rows or []:
        if len(row) >= 3:
            out.append(_make_line(row[0], row[1], float(row[2])))
    return out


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
