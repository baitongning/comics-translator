"""Discover input books and extract their pages to a work directory."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ARCHIVE_EXTS = {".cbz", ".zip", ".cbr", ".rar"}
PDF_EXTS = {".pdf"}


def natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


@dataclass
class PageMeta:
    file: str  # file name inside <book>/src
    orig_name: str  # name inside the archive / folder, or page label
    pdf_size: list[float] | None = None  # [w, h] in PDF points


@dataclass
class BookMeta:
    name: str
    kind: str  # archive | pdf | image | folder
    source: str
    pages: list[PageMeta] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BookMeta":
        d = json.loads(path.read_text(encoding="utf-8"))
        d["pages"] = [PageMeta(**p) for p in d["pages"]]
        return cls(**d)


def _is_webtoon_image(path: Path) -> bool:
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
        return w > 0 and h / w > 2.5
    except Exception:
        return False


def discover_books(inputs: list[Path]) -> list[tuple[Path, str]]:
    """Return (path, kind) for every book found in the given files / folders."""
    books: list[tuple[Path, str]] = []

    def classify(p: Path) -> str | None:
        ext = p.suffix.lower()
        if ext in ARCHIVE_EXTS:
            return "archive"
        if ext in PDF_EXTS:
            return "pdf"
        if ext in IMAGE_EXTS:
            return "image"
        return None

    for inp in inputs:
        inp = Path(inp)
        if inp.is_file():
            kind = classify(inp)
            if kind:
                books.append((inp, kind))
        elif inp.is_dir():
            entries = sorted(
                (c for c in inp.iterdir() if not c.name.startswith(".")),
                key=lambda c: natural_key(c.name),
            )
            files = [c for c in entries if c.is_file()]
            dirs = [c for c in entries if c.is_dir()]

            archives_and_pdfs = [(c, classify(c)) for c in files if classify(c) in ("archive", "pdf")]
            images = [c for c in files if classify(c) == "image"]
            image_dirs = [
                d for d in dirs
                if any(c.is_file() and classify(c) == "image" for c in d.iterdir())
            ]

            for c, k in archives_and_pdfs:
                books.append((c, k))  # type: ignore[arg-type]
            for d in image_dirs:
                books.append((d, "folder"))
            if images:
                # Treat loose images as individual books when the folder is a mixed
                # inbox, holds a single image, or contains webtoon long strips.
                treat_individual = (
                    bool(archives_and_pdfs)
                    or bool(image_dirs)
                    or len(images) == 1
                    or any(_is_webtoon_image(im) for im in images)
                )
                if treat_individual:
                    for im in images:
                        books.append((im, "image"))
                else:
                    books.append((inp, "folder"))
    return books


def _is_junk(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p.startswith(".") or p == "__MACOSX" for p in parts)


def _extract_archive(src: Path, src_dir: Path, meta: BookMeta) -> None:
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            names = [
                n for n in zf.namelist()
                if not n.endswith("/") and not _is_junk(n) and PurePosixPath(n).suffix.lower() in IMAGE_EXTS
            ]
            names.sort(key=natural_key)
            for i, n in enumerate(names, 1):
                fname = f"{i:04d}{PurePosixPath(n).suffix.lower()}"
                (src_dir / fname).write_bytes(zf.read(n))
                meta.pages.append(PageMeta(file=fname, orig_name=n))
        return

    try:
        import rarfile
    except ImportError as e:
        raise RuntimeError(f"读取 {src.name} 需要安装 rarfile（pip install rarfile）") from e

    try:
        with rarfile.RarFile(src) as rf:
            entries = []
            for info in rf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/")
                if _is_junk(norm) or PurePosixPath(norm).suffix.lower() not in IMAGE_EXTS:
                    continue
                entries.append((norm, info))
            entries.sort(key=lambda item: natural_key(item[0]))
            for i, (norm, info) in enumerate(entries, 1):
                fname = f"{i:04d}{PurePosixPath(norm).suffix.lower()}"
                (src_dir / fname).write_bytes(rf.read(info))
                meta.pages.append(PageMeta(file=fname, orig_name=norm))
    except rarfile.RarCannotExec as e:
        raise RuntimeError(
            f"解压 {src.name} 需要系统工具 unrar / unar / 7z（在 Colab 中运行：!apt-get install -y unrar）"
        ) from e


def extract_book(src: Path, kind: str, src_dir: Path, pdf_dpi: int = 200) -> BookMeta:
    src_dir.mkdir(parents=True, exist_ok=True)
    name = src.name if kind == "folder" else src.stem
    meta = BookMeta(name=name, kind=kind, source=str(src))

    if kind == "archive":
        _extract_archive(src, src_dir, meta)
    elif kind == "pdf":
        import fitz  # PyMuPDF

        with fitz.open(str(src)) as doc:
            for i, page in enumerate(doc, 1):
                fname = f"{i:04d}.png"
                pix = page.get_pixmap(dpi=pdf_dpi)
                pix.save(str(src_dir / fname))
                meta.pages.append(PageMeta(file=fname, orig_name=f"page{i}", pdf_size=[page.rect.width, page.rect.height]))
    elif kind == "image":
        fname = f"0001{src.suffix.lower()}"
        shutil.copyfile(src, src_dir / fname)
        meta.pages.append(PageMeta(file=fname, orig_name=src.name))
    elif kind == "folder":
        files = sorted(
            (c for c in src.iterdir() if c.is_file() and c.suffix.lower() in IMAGE_EXTS),
            key=lambda c: natural_key(c.name),
        )
        for i, c in enumerate(files, 1):
            fname = f"{i:04d}{c.suffix.lower()}"
            shutil.copyfile(c, src_dir / fname)
            meta.pages.append(PageMeta(file=fname, orig_name=c.name))
    else:
        raise ValueError(f"Unknown book kind: {kind}")
    return meta
