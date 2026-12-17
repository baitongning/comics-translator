"""Chinese line breaking (strict kinsoku + balanced lines) and font-size fitting (pure Python)."""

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


def _join(tokens: list[str]) -> str:
    return "".join(tokens).rstrip()


def wrap_text(text: str, max_width: float, measure: Measure) -> list[str]:
    """Wrap text within `max_width`, enforcing CJK kinsoku rules without overflowing punctuation."""
    lines: list[str] = []
    for para in text.replace("\r", "").split("\n"):
        cur: list[str] = []
        for tok in tokenize(para):
            if tok.isspace():
                if cur and not cur[-1].isspace():
                    cur.append(" ")
                continue

            cand = _join(cur) + tok if (cur and cur[-1].isspace()) else "".join(cur) + tok
            if not cur or measure(cand) <= max_width:
                cur.append(tok)
                continue

            # Overflow on a line-start-forbidden punctuation mark: pull the preceding
            # non-NO_START token (and any NO_END openers before it) to the next line.
            if tok in NO_START:
                cut = len(cur) - 1
                while cut > 0 and cur[cut].isspace():
                    cut -= 1
                while cut > 0 and cur[cut] in NO_START:
                    cut -= 1
                while cut > 0 and cur[cut - 1] in NO_END:
                    cut -= 1
                if cut > 0 and _join(cur[:cut]).strip():
                    lines.append(_join(cur[:cut]))
                    cur = [t for t in cur[cut:] if not (t.isspace() and cut == len(cur))]
                    while cur and cur[0].isspace():
                        cur.pop(0)
                    cur.append(tok)
                    continue
                # Cannot pull further without emptying the line; keep together.
                cur.append(tok)
                continue

            # Normal overflow: carry trailing NO_END openers onto the next line.
            carry: list[str] = []
            while cur and (cur[-1] in NO_END or cur[-1].isspace()):
                t = cur.pop()
                if not t.isspace():
                    carry.insert(0, t)
            if _join(cur).strip():
                lines.append(_join(cur))
            cur = carry + [tok]

        if _join(cur).strip():
            lines.append(_join(cur))
    return lines


def wrap_balanced(text: str, max_width: float, measure: Measure) -> list[str]:
    """Wrap text into balanced line widths (avoids 1-2 char orphans and oval wall touches)."""
    base = wrap_text(text, max_width, measure)
    if len(base) <= 1:
        return base
    k = len(base)
    lo, hi = max(1.0, max_width * 0.45), float(max_width)
    best = base
    for _ in range(10):
        mid = (lo + hi) / 2.0
        cand = wrap_text(text, mid, measure)
        if cand and len(cand) <= k and max(measure(l) for l in cand) <= max_width:
            best = cand
            hi = mid
        else:
            lo = mid
    return best


def fit_text(
    text: str,
    box_w: float,
    box_h: float,
    measure_at: Callable[[int], Measure],
    max_size: int,
    min_size: int,
    line_spacing: float = 1.15,
) -> tuple[int, list[str], bool]:
    """Largest font size in [min_size, max_size] whose balanced wrapped text fits the box.

    Returns (size, lines, fits). If nothing fits, returns min_size and fits=False.
    """
    lo, hi = min_size, max(min_size, max_size)
    best: tuple[int, list[str]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        m = measure_at(mid)
        lines = wrap_balanced(text, box_w, m)
        ok = bool(lines) and len(lines) * mid * line_spacing <= box_h and max(m(l) for l in lines) <= box_w
        if ok:
            best = (mid, lines)
            lo = mid + 1
        else:
            hi = mid - 1
    if best:
        return best[0], best[1], True
    m = measure_at(min_size)
    return min_size, wrap_balanced(text, box_w, m), False
