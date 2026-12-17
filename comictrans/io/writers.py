"""Pack rendered pages back into the original book format."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path, PurePosixPath

from .loaders import BookMeta, PageMeta

WEBP_MAX_DIM = 16383


def rendered_ext(meta: BookMeta, page: PageMeta) -> str:
    """Preferred file extension for a rendered page."""
    if meta.kind == "pdf":
        return ".jpg"
    ext = Path(page.file).suffix.lower()
    if ext == ".bmp":
        return ".png"
    return ext


def find_rendered(rendered_dir: Path, page: PageMeta) -> Path:
    stem = Path(page.file).stem
    matches = sorted(rendered_dir.glob(stem + ".*"))
    if not matches:
        raise FileNotFoundError(f"Rendered page missing: {rendered_dir / stem}.*")
    return matches[0]


def _swap_ext(name: str, ext: str) -> str:
    p = PurePosixPath(name)
    return str(p.with_suffix(ext)) if p.suffix.lower() != ext else name


def pack_book(meta: BookMeta, rendered_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(meta.source)

    if meta.kind == "archive":
        ext = src.suffix.lower()
        out_ext = ".cbz" if ext in (".cbr", ".rar") else ext
        out = out_dir / f"{meta.name}_zh{out_ext}"
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in meta.pages:
                f = find_rendered(rendered_dir, p)
                zf.write(f, arcname=_swap_ext(p.orig_name, f.suffix.lower()))
        return out

    if meta.kind == "pdf":
        import fitz

        out = out_dir / f"{meta.name}_zh.pdf"
        doc = fitz.open()
        for p in meta.pages:
            f = find_rendered(rendered_dir, p)
            w, h = p.pdf_size or (595, 842)
            page = doc.new_page(width=w, height=h)
            page.insert_image(page.rect, filename=str(f))
        doc.save(str(out), deflate=True, garbage=3)
        doc.close()
        return out

    if meta.kind == "image":
        f = find_rendered(rendered_dir, meta.pages[0])
        out = out_dir / f"{meta.name}_zh{f.suffix.lower()}"
        shutil.copyfile(f, out)
        return out

    if meta.kind == "folder":
        out = out_dir / f"{meta.name}_zh"
        out.mkdir(parents=True, exist_ok=True)
        for p in meta.pages:
            f = find_rendered(rendered_dir, p)
            shutil.copyfile(f, out / _swap_ext(p.orig_name, f.suffix.lower()))
        return out

    raise ValueError(f"Unknown book kind: {meta.kind}")
