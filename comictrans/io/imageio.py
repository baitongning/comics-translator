"""Unicode-safe image read/write helpers (OpenCV BGR arrays)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: Path) -> np.ndarray:
    """Read an image as 3-channel BGR uint8 (works with non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot decode image: {path}")
    return img


def imwrite(path: Path, img: np.ndarray, jpeg_quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, jpeg_quality]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    buf.tofile(str(path))
