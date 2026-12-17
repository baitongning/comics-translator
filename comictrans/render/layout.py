"""Chinese line breaking and font-size fitting (pure Python)."""

from __future__ import annotations

import re
from typing import Callable

Measure = Callable[[str], float]

# Characters that must not start a line.
NO_START = set("，。！？、；：）」』】》〉…—～·,.!?;:)]}%”’")
# Characters that must not end a line.
NO_END = set("（「『【《〈([{“‘")

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['.\-][A-Za-z0-9]+)*|\s+|.", re.S)


def tokenize(text: str) -> list[str]:
    """Latin words / numbers stay together; every CJK character is its own token."""
    return _TOKEN.findall(text)


def wrap_text(text: str, max_width: float, measure: Measure) -> list[str]:
    lines: list[str] = []
    for para in text.replace("\r", "").split("\n"):
        cur = ""
        for tok in tokenize(para):
            if tok.isspace():
                if cur:
                    cur += " "
                continue
            cand = cur + tok
            if not cur or measure(cand) <= max_width or tok in NO_START:
                cur = cand
                continue
            # Need a break before tok.
            carry = ""
            while cur and cur[-1] in NO_END:
                carry = cur[-1] + carry
                cur = cur[:-1]
            if cur.strip():
                lines.append(cur.rstrip())
            cur = carry + tok
        if cur.strip():
            lines.append(cur.rstrip())
    return lines


def fit_text(
    text: str,
    box_w: float,
    box_h: float,
    measure_at: Callable[[int], Measure],
    max_size: int,
    min_size: int,
    line_spacing: float = 1.15,
) -> tuple[int, list[str], bool]:
    """Largest font size in [min_size, max_size] whose wrapped text fits the box.

    Returns (size, lines, fits). If nothing fits, returns min_size and fits=False.
    """
    lo, hi = min_size, max(min_size, max_size)
    best: tuple[int, list[str]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        m = measure_at(mid)
        lines = wrap_text(text, box_w, m)
        ok = bool(lines) and len(lines) * mid * line_spacing <= box_h and max(m(l) for l in lines) <= box_w * 1.02
        if ok:
            best = (mid, lines)
            lo = mid + 1
        else:
            hi = mid - 1
    if best:
        return best[0], best[1], True
    m = measure_at(min_size)
    return min_size, wrap_text(text, box_w, m), False
