"""Filter obvious OCR false positives (water drops, debris lines, stray single chars)."""

from __future__ import annotations

import re

from ..models import TextBlock

_ALNUM = re.compile(r"[A-Za-z0-9]")


def is_noise_block(b: TextBlock) -> bool:
    """Return True if a detected block is almost certainly non-text artwork noise."""
    src = b.src.strip()
    alnum = "".join(_ALNUM.findall(src))
    if not alnum:
        return True

    max_conf = max((ln.conf for ln in b.lines), default=0.0)
    max_h = max((ln.height for ln in b.lines), default=0)
    box_w = b.bbox[2] - b.bbox[0]
    box_h = b.bbox[3] - b.bbox[1]

    # Isolated 1-character detections: water drops -> "O"/"0", finger curves -> "C", corner specks -> "A"/".1".
    if len(alnum) == 1:
        if b.type in ("art", "sfx"):
            return True
        # Inside bubbles, keep "I" / "I..." / "I--" or high-confidence exclamations like "O!" / "A!".
        if alnum.upper() == "I" and (len(src) >= 2 or max_conf >= 0.75):
            return False
        if alnum.isalpha() and any(p in src for p in ("!", "?", "…", "...")) and max_conf >= 0.85:
            return False
        return True

    # Tiny or low-confidence 2-character fragments on artwork/SFX (e.g. debris -> "HR", "2h", ".1").
    if b.type in ("art", "sfx"):
        if max_h < 14:
            return True
        if len(alnum) == 2 and (max_conf < 0.85 or min(box_w, box_h) < 18):
            return True
        if alnum.isdigit() and len(alnum) <= 2 and max_conf < 0.9:
            return True

    return False


def filter_noise_blocks(blocks: list[TextBlock]) -> list[TextBlock]:
    kept = [b for b in blocks if not is_noise_block(b)]
    for i, b in enumerate(kept):
        b.id = i
    return kept
