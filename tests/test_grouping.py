"""Tests for line grouping, hyphen repair, and webtoon tile deduplication."""

from comictrans.detect.grouping import assemble_text, build_blocks, group_lines
from comictrans.detect.tiling import dedupe_lines, make_tiles
from comictrans.models import TextLine


def test_group_stacked_lines_in_one_bubble():
    lines = [
        TextLine([100, 100, 260, 124], "WHERE DO YOU"),
        TextLine([90, 130, 270, 154], "THINK YOU'RE"),
        TextLine([120, 160, 240, 184], "GOING?"),
    ]
    blocks = build_blocks(lines)
    assert len(blocks) == 1
    assert blocks[0].src == "WHERE DO YOU THINK YOU'RE GOING?"
    assert blocks[0].bbox == [90, 100, 270, 184]


def test_separate_bubbles_stay_distinct():
    lines = [
        TextLine([50, 50, 180, 74], "HELLO!"),
        TextLine([400, 50, 540, 74], "WAIT UP!"),
        TextLine([50, 300, 180, 324], "NEXT PANEL"),
    ]
    groups = group_lines(lines)
    assert len(groups) == 3


def test_height_ratio_separates_sfx_from_dialogue():
    lines = [
        TextLine([100, 100, 260, 124], "WATCH OUT!"),
        TextLine([100, 134, 300, 224], "BOOM!"),  # height 90 vs 24 -> ratio > 1.8
    ]
    groups = group_lines(lines)
    assert len(groups) == 2


def test_same_row_fragments_merge():
    lines = [
        TextLine([100, 100, 160, 124], "STOP"),
        TextLine([172, 102, 240, 125], "RIGHT"),
        TextLine([252, 100, 320, 124], "THERE!"),
    ]
    blocks = build_blocks(lines)
    assert len(blocks) == 1
    assert blocks[0].src == "STOP RIGHT THERE!"


def test_assemble_text_repairs_hyphenation_only_when_appropriate():
    hyphenated = [
        TextLine([0, 0, 100, 20], "SOME-"),
        TextLine([0, 24, 100, 44], "THING"),
    ]
    assert assemble_text(hyphenated) == "SOMETHING"

    em_dash = [
        TextLine([0, 0, 100, 20], "WAIT--"),
        TextLine([0, 24, 100, 44], "NO!"),
    ]
    assert assemble_text(em_dash) == "WAIT-- NO!"


def test_make_tiles_and_dedupe_overlap():
    tiles = make_tiles(height=5000, tile_height=2000, overlap=200)
    assert tiles[0] == (0, 2000)
    assert tiles[-1][1] == 5000
    assert all(tiles[i][1] - tiles[i + 1][0] >= 200 for i in range(len(tiles) - 1))

    # Short image should stay a single tile.
    assert make_tiles(height=2200, tile_height=2000, overlap=200) == [(0, 2200)]

    # Overlap region produces a truncated line and a full line: keep the full one.
    full = TextLine([100, 1960, 300, 1990], "COMPLETE LINE", conf=0.95)
    truncated = TextLine([100, 1962, 260, 1988], "COMPLETE", conf=0.80)
    other = TextLine([100, 2100, 260, 2130], "SECOND LINE", conf=0.90)
    kept = dedupe_lines([truncated, full, other])
    assert [l.text for l in kept] == ["COMPLETE LINE", "SECOND LINE"]


def test_parse_rapid_output_formats():
    import importlib.util
    from types import SimpleNamespace

    if not importlib.util.find_spec("numpy"):
        return

    from comictrans.detect.ocr_rapid import _parse_rapid_output

    box = [[10, 20], [110, 20], [110, 44], [10, 44]]
    v3_res = SimpleNamespace(boxes=[box], txts=("HELLO!",), scores=(0.98,))
    parsed = _parse_rapid_output(v3_res)
    assert len(parsed) == 1
    assert parsed[0].text == "HELLO!"
    assert parsed[0].bbox == [10, 20, 110, 44]
    assert parsed[0].conf == 0.98

    legacy_res = ([[box, "LEGACY", 0.85]], [0.1, 0.0, 0.1])
    parsed2 = _parse_rapid_output(legacy_res)
    assert len(parsed2) == 1
    assert parsed2[0].text == "LEGACY"
    assert _parse_rapid_output(SimpleNamespace(boxes=None, txts=None, scores=None)) == []


def test_border_aware_grouping_splits_stacked_and_twin_bubbles():
    import importlib.util

    if not importlib.util.find_spec("numpy"):
        return

    import numpy as np

    # White canvas with dark background outside two vertically stacked bubbles (y=10..110 and y=120..220).
    gray = np.full((260, 300), 30, dtype=np.uint8)
    gray[15:108, 40:260] = 250  # bubble 1
    gray[122:215, 40:260] = 250  # bubble 2 (black border at y=108..122)

    lines = [
        TextLine([60, 30, 240, 54], "LINE ONE"),
        TextLine([60, 62, 240, 86], "LINE TWO"),      # same bubble as LINE ONE (gap 8)
        TextLine([60, 128, 240, 152], "BUBBLE TWO"),  # separated by dark border at y=108..122
    ]
    # Without image info, a large gap_ratio could merge them; with gray, the border splits them.
    groups = group_lines(lines, gap_ratio=2.0, gray=gray)
    assert len(groups) == 2
    assert [l.text for l in groups[0]] == ["LINE ONE", "LINE TWO"]
    assert [l.text for l in groups[1]] == ["BUBBLE TWO"]

    # Connected figure-8 twin bubbles: narrow white neck at x=135..165, dark walls pinching into [60..240].
    gray_twin = gray.copy()
    gray_twin[108:122, 135:165] = 250
    groups_twin = group_lines(lines, gap_ratio=2.0, gray=gray_twin)
    assert len(groups_twin) == 2

    # Two side-by-side bubbles separated by a dark vertical border.
    gray_h = np.full((120, 320), 30, dtype=np.uint8)
    gray_h[15:105, 15:150] = 250
    gray_h[15:105, 165:305] = 250
    h_lines = [
        TextLine([30, 45, 140, 70], "LEFT"),
        TextLine([170, 45, 280, 70], "RIGHT"),
    ]
    assert len(group_lines(h_lines, gap_ratio=0.75, gray=gray_h)) == 2

    # Two side-by-side CONNECTED twin bubbles: white bridge in the middle (y=55..80),
    # dark V-notch above (y=15..55) and below (y=80..110), while left/right bubbles stay bright.
    gray_htwin = np.full((130, 320), 30, dtype=np.uint8)
    gray_htwin[15:115, 15:150] = 250   # left bubble
    gray_htwin[15:115, 165:305] = 250  # right bubble
    gray_htwin[55:80, 150:165] = 250   # white connecting bridge right across middle row
    htwin_lines = [
        TextLine([30, 56, 146, 78], "LEFT MID"),
        TextLine([160, 56, 280, 78], "RIGHT MID"),  # gap=14 < 0.75*22=16.5, passes through white bridge!
    ]
    assert len(group_lines(htwin_lines, gap_ratio=0.75, gray=gray_htwin)) == 2


def test_classify_crowded_white_bubble_vs_art():
    import importlib.util

    if not importlib.util.find_spec("numpy"):
        return

    import numpy as np
    from comictrans.detect.classify import classify_block
    from comictrans.models import TextBlock

    # White bubble touching a dark border closely on one side + top (like a panel-edge bubble).
    gray = np.full((160, 240), 40, dtype=np.uint8)
    gray[10:120, 20:220] = 252
    lines = [
        TextLine([28, 16, 212, 42], "FIRST LINE"),
        TextLine([26, 48, 214, 74], "SECOND LINE"),
        TextLine([50, 80, 190, 106], "THIRD LINE"),
    ]
    block = TextBlock(0, [26, 16, 214, 106], lines, src="FIRST LINE SECOND LINE THIRD LINE")
    assert classify_block(gray, block, page_median_h=26.0) == "bubble"

    # Textured dark/noisy artwork behind text should remain "art".
    rng = np.random.default_rng(42)
    noisy = rng.integers(30, 190, size=(120, 220), dtype=np.uint8)
    art_block = TextBlock(1, [40, 40, 180, 70], [TextLine([40, 40, 180, 70], "CLANG")], src="CLANG")
    assert classify_block(noisy, art_block, page_median_h=26.0) == "art"


def test_filter_noise_blocks():
    from comictrans.detect.filter import filter_noise_blocks
    from comictrans.models import TextBlock

    blocks = [
        TextBlock(0, [10, 10, 30, 35], [TextLine([10, 10, 30, 35], "C", 0.9)], src="C", type="art"),
        TextBlock(1, [10, 10, 30, 35], [TextLine([10, 10, 30, 35], "O", 0.8)], src="O", type="bubble"),
        TextBlock(2, [10, 10, 40, 35], [TextLine([10, 10, 40, 35], "I...", 0.9)], src="I...", type="bubble"),
        TextBlock(3, [10, 10, 35, 25], [TextLine([10, 10, 35, 25], "HR", 0.7)], src="HR", type="art"),
        TextBlock(4, [10, 10, 120, 60], [TextLine([10, 10, 120, 60], "BOOM!", 0.95)], src="BOOM!", type="sfx"),
        TextBlock(5, [10, 10, 120, 40], [TextLine([10, 10, 120, 40], "YES.", 0.98)], src="YES.", type="bubble"),
    ]
    kept = filter_noise_blocks(blocks)
    assert [b.src for b in kept] == ["I...", "BOOM!", "YES."]
    assert [b.id for b in kept] == [0, 1, 2]


def test_rapid_detector_falls_back_on_lazy_unsupported_config():
    import importlib.util
    import sys
    import types
    from enum import Enum

    if not all(importlib.util.find_spec(m) for m in ("numpy", "pydantic", "yaml")):
        return

    from comictrans.config import OcrCfg
    from comictrans.detect.ocr_rapid import RapidDetector

    class EngineType(Enum):
        TORCH = "torch"
        ONNXRUNTIME = "onnxruntime"

    class LangDet(Enum):
        CH = "ch"

    class LangRec(Enum):
        EN = "en"
        CH = "ch"

    class ModelType(Enum):
        MOBILE = "mobile"

    class OCRVersion(Enum):
        PPOCRV5 = "PP-OCRv5"
        PPOCRV4 = "PP-OCRv4"

    attempts = []

    class FakeRapidOCR:
        def __init__(self, params=None):
            self.params = params or {}

        def _load_rec_model(self):
            key = (self.params.get("Rec.engine_type"), self.params.get("Rec.ocr_version"), self.params.get("Rec.lang_type"))
            attempts.append(key)
            # Simulate RapidOCR 3.10 rejecting torch.PP-OCRv5.rec.en.mobile lazily
            if key == (EngineType.TORCH, OCRVersion.PPOCRV5, LangRec.EN):
                raise ValueError("Unsupported configuration: torch.PP-OCRv5.rec.en.mobile")

        def _load_det_model(self):
            pass

    fake_rapid = types.ModuleType("rapidocr")
    fake_rapid.EngineType = EngineType
    fake_rapid.LangDet = LangDet
    fake_rapid.LangRec = LangRec
    fake_rapid.ModelType = ModelType
    fake_rapid.OCRVersion = OCRVersion
    fake_rapid.RapidOCR = FakeRapidOCR

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)

    prev_r, prev_t = sys.modules.get("rapidocr"), sys.modules.get("torch")
    sys.modules["rapidocr"] = fake_rapid
    sys.modules["torch"] = fake_torch
    try:
        det = RapidDetector(OcrCfg())
        assert attempts[0] == (EngineType.TORCH, OCRVersion.PPOCRV5, LangRec.EN)
        assert det.ocr.params["Rec.ocr_version"] == OCRVersion.PPOCRV4
        assert det.ocr.params["Det.ocr_version"] == OCRVersion.PPOCRV5
    finally:
        if prev_r is None:
            sys.modules.pop("rapidocr", None)
        else:
            sys.modules["rapidocr"] = prev_r
        if prev_t is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_t
