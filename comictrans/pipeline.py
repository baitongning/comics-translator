"""End-to-end pipeline: extract -> detect -> translate -> inpaint -> render -> pack.

Every stage writes its result into work/<book>/ and is skipped when the result
already exists, so an interrupted run (e.g. a Colab disconnect) can resume.
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

import cv2
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from .config import Config
from .io.imageio import imread, imwrite
from .io.loaders import BookMeta, discover_books, extract_book
from .io.writers import WEBP_MAX_DIM, pack_book, rendered_ext
from .models import PageData

log = logging.getLogger(__name__)


def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip() or "book"


def _progress() -> Progress:
    return Progress(
        TextColumn("[bold blue]{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn()
    )


class Pipeline:
    def __init__(self, cfg: Config, work_root: Path):
        self.cfg = cfg
        self.work_root = Path(work_root)
        self._detector = None
        self._translator = None
        self._inpainter = None
        self._renderer = None

    # -- lazily created components ----------------------------------------
    @property
    def detector(self):
        if self._detector is None:
            if self.cfg.ocr.backend == "paddle":
                from .detect.ocr_paddle import PaddleDetector

                self._detector = PaddleDetector(self.cfg.ocr)
            else:
                from .detect.ocr_rapid import RapidDetector

                self._detector = RapidDetector(self.cfg.ocr)
        return self._detector

    @property
    def translator(self):
        if self._translator is None:
            from .translate import Glossary, TranslationCache, create_translator

            glossary = Glossary.load(self.cfg.glossary)
            cache = TranslationCache(self.work_root / "cache.sqlite")
            self._translator = create_translator(self.cfg.translator, glossary, cache)
        return self._translator

    @property
    def inpainter(self):
        if self._inpainter is None:
            from .inpaint.inpainter import Inpainter

            self._inpainter = Inpainter(self.cfg.inpaint)
        return self._inpainter

    @property
    def renderer(self):
        if self._renderer is None:
            from .fonts import ensure_fonts
            from .render.renderer import Renderer

            ensure_fonts(Path(self.cfg.render.font_dir), [self.cfg.render.font, self.cfg.render.sfx_font])
            self._renderer = Renderer(self.cfg.render)
        return self._renderer

    # -- entry points -------------------------------------------------------
    def run(self, inputs: list[Path], out_dir: Path, force: bool = False) -> list[Path]:
        books = discover_books(inputs)
        if not books:
            log.error("No comic files found in %s", [str(i) for i in inputs])
            return []
        outputs = []
        for path, kind in books:
            log.info("[bold]Book:[/bold] %s (%s)", path, kind, extra={"markup": True})
            outputs.append(self.process_book(path, kind, out_dir, force))
        return outputs

    def process_book(self, path: Path, kind: str, out_dir: Path, force: bool = False) -> Path:
        name = path.name if kind == "folder" else path.stem
        book_dir = self.work_root / safe_name(name)
        if force and book_dir.exists():
            shutil.rmtree(book_dir)
        meta = self._extract(path, kind, book_dir)
        self._detect(meta, book_dir)
        self._translate(meta, book_dir)
        self._inpaint(meta, book_dir)
        return self.render_book(book_dir, out_dir, meta)

    def render_book(self, book_dir: Path, out_dir: Path, meta: BookMeta | None = None) -> Path:
        meta = meta or BookMeta.load(book_dir / "book.json")
        rendered_dir = book_dir / "rendered"
        if rendered_dir.exists():
            shutil.rmtree(rendered_dir)
        rendered_dir.mkdir(parents=True)
        with _progress() as prog:
            task = prog.add_task("render", total=len(meta.pages))
            for p in meta.pages:
                stem = Path(p.file).stem
                page = PageData.load(book_dir / "pages" / f"{stem}.json")
                clean = imread(book_dir / "clean" / f"{stem}.png")
                img = self.renderer.render_page(clean, page)
                ext = rendered_ext(meta, p)
                if ext == ".webp" and max(img.size) > WEBP_MAX_DIM:
                    ext = ".png"
                out = rendered_dir / f"{stem}{ext}"
                if ext in (".jpg", ".jpeg"):
                    img.save(out, quality=self.cfg.io.jpeg_quality)
                elif ext == ".webp":
                    img.save(out, quality=self.cfg.io.jpeg_quality)
                else:
                    img.save(out)
                prog.advance(task)
        result = pack_book(meta, rendered_dir, Path(out_dir))
        log.info("Output: %s", result)
        return result

    # -- stages -------------------------------------------------------------
    def _extract(self, path: Path, kind: str, book_dir: Path) -> BookMeta:
        meta_path = book_dir / "book.json"
        if meta_path.exists():
            return BookMeta.load(meta_path)
        book_dir.mkdir(parents=True, exist_ok=True)
        meta = extract_book(path, kind, book_dir / "src", self.cfg.io.pdf_dpi)
        meta.save(meta_path)
        log.info("Extracted %d pages", len(meta.pages))
        return meta

    def _detect(self, meta: BookMeta, book_dir: Path) -> None:
        from .detect.classify import classify_blocks
        from .detect.filter import filter_noise_blocks
        from .detect.grouping import build_blocks
        from .render.style import estimate_style

        todo = [p for p in meta.pages if not (book_dir / "pages" / f"{Path(p.file).stem}.json").exists()]
        if not todo:
            return
        with _progress() as prog:
            task = prog.add_task("detect", total=len(todo))
            for p in todo:
                img = imread(book_dir / "src" / p.file)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                lines = self.detector.detect(img, self.cfg.webtoon)
                blocks = build_blocks(
                    lines,
                    self.cfg.grouping.line_gap_ratio,
                    self.cfg.grouping.height_ratio,
                    gray=gray,
                )
                classify_blocks(gray, blocks)
                blocks = filter_noise_blocks(blocks)
                for b in blocks:
                    b.style = estimate_style(img, b, self.cfg.render.match_style)
                page = PageData(image=p.file, size=[img.shape[1], img.shape[0]], blocks=blocks)
                page.save(book_dir / "pages" / f"{Path(p.file).stem}.json")
                prog.advance(task)

    def _translate(self, meta: BookMeta, book_dir: Path) -> None:
        paths = [book_dir / "pages" / f"{Path(p.file).stem}.json" for p in meta.pages]
        history: list[list[dict[str, str]]] = []  # per page [{src, zh}]
        n_ctx = self.cfg.translator.context_pages
        with _progress() as prog:
            task = prog.add_task("translate", total=len(paths))
            for path in paths:
                page = PageData.load(path)
                if page.needs_translation():
                    context = [c for h in history[-n_ctx:] for c in h][-40:] if n_ctx > 0 else []
                    blocks = [b for b in page.items_to_translate() if not b.zh.strip()]
                    items = [{"id": b.id, "type": b.type, "text": b.src} for b in blocks]
                    result = self.translator.translate_page(items, context)
                    for b in blocks:
                        if b.id in result:
                            b.zh = (result[b.id] or "").strip()
                            if not b.zh:
                                # Translator intentionally dropped OCR noise -> leave original pixels untouched.
                                b.skip = True
                                log.debug("Skipping OCR noise %r", b.src)
                    page.save(path)
                history.append([{"src": b.src, "zh": b.zh} for b in page.items_to_translate() if b.zh])
                prog.advance(task)

    def _inpaint(self, meta: BookMeta, book_dir: Path) -> None:
        todo = [p for p in meta.pages if not (book_dir / "clean" / f"{Path(p.file).stem}.png").exists()]
        if not todo:
            return
        with _progress() as prog:
            task = prog.add_task("inpaint", total=len(todo))
            for p in todo:
                stem = Path(p.file).stem
                page = PageData.load(book_dir / "pages" / f"{stem}.json")
                img = imread(book_dir / "src" / p.file)
                clean = self.inpainter.inpaint_page(img, page.blocks) if page.blocks else img
                imwrite(book_dir / "clean" / f"{stem}.png", clean)
                prog.advance(task)
