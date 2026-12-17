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
