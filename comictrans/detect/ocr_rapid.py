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


def _eager_load(ocr: Any) -> None:
    """Force RapidOCR 3.x lazy det/rec models to validate and load during __init__."""
    # Load rec first: unsupported language/version combos fail here instantaneously before downloading det.
    if hasattr(ocr, "_load_rec_model"):
        ocr._load_rec_model()
    if hasattr(ocr, "_load_det_model"):
        ocr._load_det_model()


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

        v5 = getattr(OCRVersion, "PPOCRV5", None)
        v4 = getattr(OCRVersion, "PPOCRV4", None)
        versions = [v for v in (v5, v4) if v is not None]

        def make_params(det_eng, det_ver, rec_eng, rec_ver, r_lang) -> dict[str, Any]:
            p = dict(base_params)
            p.update({
                "Det.engine_type": det_eng,
                "Det.ocr_version": det_ver,
                "Rec.engine_type": rec_eng,
                "Rec.ocr_version": rec_ver,
                "Rec.lang_type": r_lang,
            })
            if det_eng == EngineType.TORCH or rec_eng == EngineType.TORCH:
                p["EngineConfig.torch.use_cuda"] = use_cuda
            return p

        # Build ordered candidate configurations:
        # prefer PyTorch GPU det + best supported English rec, falling back smoothly to ONNX / multilingual.
        candidates: list[tuple[str, dict[str, Any]]] = []
        want_torch = cfg.engine in ("auto", "torch") and has_torch
        want_onnx = cfg.engine in ("auto", "onnxruntime")

        if want_torch and versions:
            det_ver = versions[0]
            for rv in versions:
                candidates.append(
                    (f"torch/{det_ver.value}+torch/{rv.value}/{cfg.lang}",
                     make_params(EngineType.TORCH, det_ver, EngineType.TORCH, rv, rec_lang))
                )
            if want_onnx:
                # Hybrid: GPU PyTorch detector + ONNX dedicated English recognizer.
                for rv in versions:
                    candidates.append(
                        (f"torch/{det_ver.value}+onnx/{rv.value}/{cfg.lang}",
                         make_params(EngineType.TORCH, det_ver, EngineType.ONNXRUNTIME, rv, rec_lang))
                    )
            if len(versions) > 1:
                candidates.append(
                    (f"torch/{versions[1].value}+torch/{versions[1].value}/{cfg.lang}",
                     make_params(EngineType.TORCH, versions[1], EngineType.TORCH, versions[1], rec_lang))
                )
            # PP-OCRv5 CH recognizer is multilingual (supports English/numbers as well).
            candidates.append(
                (f"torch/{det_ver.value}+torch/{det_ver.value}/ch",
                 make_params(EngineType.TORCH, det_ver, EngineType.TORCH, det_ver, LangRec.CH))
            )

        if want_onnx and versions:
            for ver in versions:
                candidates.append(
                    (f"onnx/{ver.value}/{cfg.lang}",
                     make_params(EngineType.ONNXRUNTIME, ver, EngineType.ONNXRUNTIME, ver, rec_lang))
                )

        # Final fallback: RapidOCR defaults
        default_p = {"Global.use_cls": False}
        if "Global.model_root_dir" in base_params:
            default_p["Global.model_root_dir"] = base_params["Global.model_root_dir"]
        candidates.append(("default", default_p))

        last_err: Exception | None = None
        self.ocr = None
        for label, params in candidates:
            merged = dict(params)
            merged.update(cfg.extra)
            try:
                ocr = RapidOCR(params=merged)
                _eager_load(ocr)
                self.ocr = ocr
                log.info("RapidOCR ready (%s, cuda=%s)", label, use_cuda if "torch" in label else False)
                break
            except Exception as e:
                # Some RapidOCR versions don't accept Global.model_root_dir; retry once without it.
                if "Global.model_root_dir" in merged and "Unsupported configuration" not in str(e):
                    merged.pop("Global.model_root_dir", None)
                    try:
                        ocr = RapidOCR(params=merged)
                        _eager_load(ocr)
                        self.ocr = ocr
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
