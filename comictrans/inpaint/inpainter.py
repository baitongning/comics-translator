"""Erase original text: flat fill on uniform backgrounds, LaMa on complex ones."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np

from ..config import InpaintCfg
from ..models import TextBlock
from .mask import block_mask

log = logging.getLogger(__name__)

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


class LamaModel:
    """Big-LaMa TorchScript model (same weights as the simple-lama-inpainting package)."""

    def __init__(self, device: str | None = None, cache_dir: Path | None = None):
        import torch

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if cache_dir is None:
            env_cache = os.environ.get("COMICTRANS_CACHE_DIR")
            cache_dir = Path(env_cache) if env_cache else (Path.home() / ".cache" / "comictrans")
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / "big-lama.pt"
        if not path.exists():
            log.info("Downloading LaMa model to %s", path)
            torch.hub.download_url_to_file(LAMA_URL, str(path))
        self.model = torch.jit.load(str(path), map_location=self.device).eval()
        log.info("LaMa loaded on %s", self.device)

    def __call__(self, img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = img_rgb.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        img = np.pad(img_rgb, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        msk = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
        img_t = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).to(self.device)
        msk_t = (torch.from_numpy(msk)[None, None].float() > 0).float().to(self.device)
        with torch.inference_mode():
            out = self.model(img_t, msk_t)
        res = out[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
        return res[:h, :w]


class Inpainter:
    def __init__(self, cfg: InpaintCfg):
        self.cfg = cfg
        self._lama: LamaModel | None = None
        self._lama_failed = False

    def _get_lama(self) -> LamaModel | None:
        if self._lama_failed:
            return None
        if self._lama is None:
            try:
                self._lama = LamaModel(self.cfg.device)
            except Exception as e:
                self._lama_failed = True
                log.warning(
                    "LaMa (PyTorch) unavailable (%s); falling back to OpenCV Telea inpainting for complex backgrounds.",
                    e,
                )
                return None
        return self._lama

    def inpaint_page(self, img_bgr: np.ndarray, blocks: list[TextBlock]) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        out = img_bgr.copy()
        for b in blocks:
            if b.skip or not b.lines:
                continue
            bm = block_mask(gray, b)
            if not bm.dilated.any():
                continue
            if self.cfg.method != "lama" and self._try_fill(out, bm):
                continue
            self._lama_block(out, bm)
        return out

    def _try_fill(self, out: np.ndarray, bm) -> bool:
        h, w = bm.shape
        crop = out[bm.y0:bm.y0 + h, bm.x0:bm.x0 + w]
        mask = bm.dilated
        ring = cv2.dilate(mask, np.ones((9, 9), np.uint8)) & ~mask
        px = crop[ring > 0]
        if px.size == 0:
            return False
        std = float(px.std(axis=0).max())
        if self.cfg.method == "fill" or std < self.cfg.uniform_std_threshold:
            crop[mask > 0] = np.median(px, axis=0).astype(np.uint8)
            return True
        return False

    def _lama_block(self, out: np.ndarray, bm) -> None:
        H, W = out.shape[:2]
        ys, xs = np.nonzero(bm.dilated)
        mx0, my0 = bm.x0 + int(xs.min()), bm.y0 + int(ys.min())
        mx1, my1 = bm.x0 + int(xs.max()) + 1, bm.y0 + int(ys.max()) + 1
        ctx = max(48, int(0.4 * max(mx1 - mx0, my1 - my0)))
        x0, y0 = max(0, mx0 - ctx), max(0, my0 - ctx)
        x1, y1 = min(W, mx1 + ctx), min(H, my1 + ctx)

        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        h, w = bm.shape
        sx0, sy0 = bm.x0 - x0, bm.y0 - y0
        mask[sy0:sy0 + h, sx0:sx0 + w] = bm.dilated
        target = out[y0:y1, x0:x1]

        lama = self._get_lama()
        if lama is None:
            repaired = cv2.inpaint(target, mask, 5, cv2.INPAINT_TELEA)
            target[mask > 0] = repaired[mask > 0]
            return

        region = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
        scale = min(1.0, self.cfg.lama_max_side / max(region.shape[:2]))
        if scale < 1.0:
            size = (max(8, int(region.shape[1] * scale)), max(8, int(region.shape[0] * scale)))
            small = cv2.resize(region, size, interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            res = lama(small, small_mask)
            res = cv2.resize(res, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_CUBIC)
        else:
            res = lama(region, mask)

        res_bgr = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
        target[mask > 0] = res_bgr[mask > 0]
