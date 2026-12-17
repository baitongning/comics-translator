"""Tests for Chinese line breaking (kinsoku) and font-size binary search."""

from comictrans.render.layout import NO_END, NO_START, fit_text, tokenize, wrap_balanced, wrap_text


def _mono_measure(char_w: float):
    """Simple deterministic width model: CJK = char_w, ASCII = 0.6 * char_w."""
    def measure(s: str) -> float:
        return sum(char_w * (0.6 if ord(c) < 128 else 1.0) for c in s)
    return measure


def test_tokenize_keeps_latin_words_together():
    assert tokenize("你好Spider-Man！") == ["你", "好", "Spider-Man", "！"]


def test_wrap_text_respects_no_start_punctuation():
    # Width fits 4 full-width chars; the comma must neither start line 2 nor overflow max_width.
    m = _mono_measure(10)
    lines = wrap_text("一二三四，五六七八。", max_width=40, measure=m)
    for ln in lines[1:]:
        assert ln[0] not in NO_START
    assert all(m(ln) <= 40 for ln in lines)


def test_wrap_balanced_eliminates_orphan_last_line():
    m = _mono_measure(10)
    text = "他根本搞不懂这个，将军，不管他面试时用过多少大词儿。"
    lines = wrap_balanced(text, max_width=120, measure=m)
    assert len(lines) == 3
    assert all(m(ln) <= 120 for ln in lines)
    assert len(lines[-1]) >= 6  # no 1-2 char orphan like "儿。"


def test_wrap_text_respects_no_end_punctuation():
    # Width fits 4 chars; opening quote before 5th char must move to line 2.
    lines = wrap_text("他说：「你好世界」", max_width=40, measure=_mono_measure(10))
    for ln in lines[:-1]:
        assert ln[-1] not in NO_END


def test_wrap_text_preserves_explicit_newlines():
    lines = wrap_text("第一行\n第二行", max_width=200, measure=_mono_measure(10))
    assert lines == ["第一行", "第二行"]


def test_fit_text_picks_largest_size_that_fits():
    size, lines, fits = fit_text(
        text="你以为你要去哪儿？",
        box_w=120,
        box_h=90,
        measure_at=lambda s: _mono_measure(float(s)),
        max_size=40,
        min_size=12,
        line_spacing=1.15,
    )
    assert fits is True
    assert 12 <= size <= 40
    # Verify the next size up would NOT fit.
    if size < 40:
        m_next = _mono_measure(float(size + 1))
        next_lines = wrap_text("你以为你要去哪儿？", 120, m_next)
        too_tall = len(next_lines) * (size + 1) * 1.15 > 90
        too_wide = max(m_next(l) for l in next_lines) > 120 * 1.02
        assert too_tall or too_wide


def test_fit_text_reports_overflow_at_min_size():
    size, lines, fits = fit_text(
        text="这是一段非常非常长的台词，无论如何都塞不进这么小的气泡框里。",
        box_w=40,
        box_h=20,
        measure_at=lambda s: _mono_measure(float(s)),
        max_size=30,
        min_size=12,
    )
    assert fits is False
    assert size == 12
    assert len(lines) >= 1
