"""Tests for book discovery, CBZ roundtrip, PageData serialization, and optional image helpers."""

import zipfile
from pathlib import Path

from comictrans.io.loaders import BookMeta, discover_books, extract_book, natural_key
from comictrans.io.writers import pack_book
from comictrans.models import PageData, Style, TextBlock, TextLine


def test_natural_key_sorting():
    names = ["page10.png", "page2.png", "page1.png", "page100.png"]
    assert sorted(names, key=natural_key) == ["page1.png", "page2.png", "page10.png", "page100.png"]


def test_cbz_extract_and_pack_roundtrip(tmp_path: Path):
    cbz = tmp_path / "sample.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("ch1/10.jpg", b"IMG10")
        zf.writestr("ch1/2.jpg", b"IMG2")
        zf.writestr("ch1/1.jpg", b"IMG1")
        zf.writestr("__MACOSX/ch1/._1.jpg", b"JUNK")
        zf.writestr(".DS_Store", b"JUNK")

    work_src = tmp_path / "work" / "src"
    meta = extract_book(cbz, "archive", work_src)
    assert [p.orig_name for p in meta.pages] == ["ch1/1.jpg", "ch1/2.jpg", "ch1/10.jpg"]
    assert [p.file for p in meta.pages] == ["0001.jpg", "0002.jpg", "0003.jpg"]

    # Simulate rendered outputs and repack.
    rendered = tmp_path / "work" / "rendered"
    rendered.mkdir()
    for p in meta.pages:
        (rendered / p.file).write_bytes(b"ZH_" + (work_src / p.file).read_bytes())

    out_cbz = pack_book(meta, rendered, tmp_path / "out")
    assert out_cbz.name == "sample_zh.cbz"
    with zipfile.ZipFile(out_cbz) as zf:
        assert zf.namelist() == ["ch1/1.jpg", "ch1/2.jpg", "ch1/10.jpg"]
        assert zf.read("ch1/2.jpg") == b"ZH_IMG2"


def test_discover_books_mixed_inbox_and_subfolders(tmp_path: Path):
    inbox = tmp_path / "input"
    inbox.mkdir()
    (inbox / "vol1.cbz").write_bytes(b"zip")
    (inbox / "vol1b.cbr").write_bytes(b"rar")
    (inbox / "vol2.pdf").write_bytes(b"pdf")
    (inbox / "strip1.png").write_bytes(b"png")
    ch = inbox / "chapter_dir"
    ch.mkdir()
    (ch / "01.jpg").write_bytes(b"jpg")
    (ch / "02.jpg").write_bytes(b"jpg")

    found = discover_books([inbox])
    kinds = {p.name: k for p, k in found}
    assert kinds == {
        "vol1.cbz": "archive",
        "vol1b.cbr": "archive",
        "vol2.pdf": "pdf",
        "strip1.png": "image",
        "chapter_dir": "folder",
    }

    # A standalone folder containing only chapter images is discovered as one folder book.
    only_ch = discover_books([ch])
    assert only_ch == [(ch, "folder")]


def test_cbr_zip_disguised_and_rarfile_extraction(tmp_path: Path):
    import sys
    import types

    # Case 1: ZIP archive named .cbr -> extracted via zipfile and packed as _zh.cbz.
    fake_cbr = tmp_path / "misnamed.cbr"
    with zipfile.ZipFile(fake_cbr, "w") as zf:
        zf.writestr("02.jpg", b"IMG2")
        zf.writestr("01.jpg", b"IMG1")
    src1 = tmp_path / "w1" / "src"
    meta1 = extract_book(fake_cbr, "archive", src1)
    assert [p.orig_name for p in meta1.pages] == ["01.jpg", "02.jpg"]
    ren1 = tmp_path / "w1" / "rendered"
    ren1.mkdir()
    for p in meta1.pages:
        (ren1 / p.file).write_bytes(b"Z_" + (src1 / p.file).read_bytes())
    out1 = pack_book(meta1, ren1, tmp_path / "out1")
    assert out1.name == "misnamed_zh.cbz"

    # Case 2: Non-ZIP .cbr -> extracted via rarfile (mocked here for portability).
    rar_cbr = tmp_path / "real.cbr"
    rar_cbr.write_bytes(b"Rar!\x1a\x07\x00dummy")

    class _Info:
        def __init__(self, filename: str, is_dir: bool = False):
            self.filename = filename
            self._dir = is_dir

        def is_dir(self) -> bool:
            return self._dir

    payloads = {
        r"ch1\10.jpg": b"R10",
        r"ch1\2.jpg": b"R2",
        r"__MACOSX\._2.jpg": b"JUNK",
    }

    class _FakeRarFile:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def infolist(self):
            return [_Info("ch1\\", True)] + [_Info(k) for k in payloads]

        def read(self, info):
            return payloads[info.filename]

    fake_mod = types.ModuleType("rarfile")
    fake_mod.RarFile = _FakeRarFile
    fake_mod.RarCannotExec = RuntimeError
    prev = sys.modules.get("rarfile")
    sys.modules["rarfile"] = fake_mod
    try:
        src2 = tmp_path / "w2" / "src"
        meta2 = extract_book(rar_cbr, "archive", src2)
        assert [p.orig_name for p in meta2.pages] == ["ch1/2.jpg", "ch1/10.jpg"]
        assert (src2 / "0001.jpg").read_bytes() == b"R2"
        assert (src2 / "0002.jpg").read_bytes() == b"R10"
        ren2 = tmp_path / "w2" / "rendered"
        ren2.mkdir()
        for p in meta2.pages:
            (ren2 / p.file).write_bytes((src2 / p.file).read_bytes())
        out2 = pack_book(meta2, ren2, tmp_path / "out2")
        assert out2.name == "real_zh.cbz"
        with zipfile.ZipFile(out2) as zf:
            assert zf.namelist() == ["ch1/2.jpg", "ch1/10.jpg"]
    finally:
        if prev is None:
            sys.modules.pop("rarfile", None)
        else:
            sys.modules["rarfile"] = prev


def test_page_data_and_book_meta_roundtrip(tmp_path: Path):
    page = PageData(
        image="0001.png",
        size=[800, 1200],
        blocks=[
            TextBlock(
                id=0,
                bbox=[10, 20, 200, 80],
                lines=[TextLine([10, 20, 200, 50], "HELLO", 0.99, [[10, 20], [200, 20], [200, 50], [10, 50]])],
                src="HELLO",
                zh="你好",
                type="bubble",
                style=Style("#112233", "#ffffff", 2, 28),
            )
        ],
    )
    p = tmp_path / "0001.json"
    page.save(p)
    loaded = PageData.load(p)
    assert loaded == page
    assert loaded.needs_translation() is False

    meta = BookMeta(name="demo", kind="archive", source="demo.cbz")
    mp = tmp_path / "book.json"
    meta.save(mp)
    assert BookMeta.load(mp) == meta


def test_synthetic_bubble_inpaint_and_style(tmp_path: Path):
    """Runs when opencv/numpy/PIL are available (e.g. in Colab)."""
    import importlib.util

    if not all(importlib.util.find_spec(m) for m in ("cv2", "numpy", "PIL")):
        return

    import cv2
    import numpy as np
    from comictrans.config import InpaintCfg
    from comictrans.detect.classify import classify_blocks
    from comictrans.inpaint.inpainter import Inpainter
    from comictrans.render.renderer import expand_box
    from comictrans.render.style import estimate_style

    # Synthetic white bubble with black border and black text on a grey canvas.
    img = np.full((300, 400, 3), 120, dtype=np.uint8)
    cv2.ellipse(img, (200, 150), (140, 80), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (200, 150), (140, 80), 0, 0, 360, (0, 0, 0), 3)
    cv2.putText(img, "HELLO", (135, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)

    block = TextBlock(id=0, bbox=[130, 130, 265, 165], lines=[TextLine([130, 130, 265, 165], "HELLO")], src="HELLO")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    classify_blocks(gray, [block])
    assert block.type == "bubble"

    style = estimate_style(img, block, match_style=True)
    assert style.color.startswith("#")
    # Dark text color expected (all channels < 60).
    r, g, b = (int(style.color[i:i + 2], 16) for i in (1, 3, 5))
    assert max(r, g, b) < 80

    # Flat fill should erase the text cleanly without invoking LaMa.
    clean = Inpainter(InpaintCfg(method="auto")).inpaint_page(img, [block])
    patch = clean[130:165, 130:265]
    assert float(patch.mean()) > 240

    # Verify flood-fill safe bubble mask stays strictly inside the white oval and fits Chinese text.
    from comictrans.render.renderer import extract_bubble_safe_mask, fit_text_in_bubble

    clean_gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    sb = extract_bubble_safe_mask(clean_gray, block.bbox)
    assert sb is not None
    size, placed, fits = fit_text_in_bubble(
        "他根本搞不懂这个，将军，不管他面试时用过多少大词儿。",
        sb,
        measure_at=lambda s: (lambda t: len(t) * float(s)),
        max_size=26,
        min_size=12,
    )
    assert fits is True
    assert size >= 14
    for cx, cy, _ in placed:
        assert clean_gray[int(cy), int(cx)] > 240

    # Expanding inside the clean bubble should enlarge the box without crossing the border.
    expanded = expand_box(clean_gray, block.bbox)
    assert expanded[0] < block.bbox[0] and expanded[2] > block.bbox[2]
    assert expanded[1] < block.bbox[1] and expanded[3] > block.bbox[3]
