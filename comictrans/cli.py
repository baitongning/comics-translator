"""Command line interface."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import List, Optional

import typer
from rich.logging import RichHandler

from .config import load_config

app = typer.Typer(add_completion=False, help="把英文漫画自动翻译成简体中文。")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
        force=True,
    )
    for noisy in ("httpx", "openai", "urllib3", "PIL", "paddle", "paddlex", "ppocr"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def run(
    inputs: List[Path] = typer.Argument(..., help="漫画文件（cbz/cbr/zip/rar/pdf/长图）或包含它们的文件夹"),
    output: Path = typer.Option(Path("output"), "-o", "--output", help="输出目录"),
    config: Optional[Path] = typer.Option(Path("config.yaml"), "-c", "--config", help="配置文件"),
    work: Path = typer.Option(Path("work"), "-w", "--work", help="中间文件目录（断点续跑用）"),
    force: bool = typer.Option(False, "--force", help="丢弃已有中间结果，全部重跑"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """全流程：检测 → 翻译 → 擦除 → 嵌字 → 打包。"""
    _setup_logging(verbose)
    from .pipeline import Pipeline

    cfg = load_config(config)
    outputs = Pipeline(cfg, work).run(inputs, output, force=force)
    if not outputs:
        raise typer.Exit(code=1)


@app.command()
def render(
    book_dirs: List[Path] = typer.Argument(..., help="work/ 下的书目录（手动修改 pages/*.json 后使用）"),
    output: Path = typer.Option(Path("output"), "-o", "--output"),
    config: Optional[Path] = typer.Option(Path("config.yaml"), "-c", "--config"),
    re_inpaint: bool = typer.Option(False, "--re-inpaint", help="重新擦除底图（修改了 skip 字段时使用）"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """只重新渲染并打包（不再调用 OCR / 翻译）。"""
    _setup_logging(verbose)
    from .io.loaders import BookMeta
    from .pipeline import Pipeline

    cfg = load_config(config)
    for d in book_dirs:
        pipe = Pipeline(cfg, d.parent)
        if re_inpaint:
            clean_dir = d / "clean"
            if clean_dir.exists():
                shutil.rmtree(clean_dir)
            pipe._inpaint(BookMeta.load(d / "book.json"), d)
        pipe.render_book(d, output)


@app.command()
def retranslate(
    book_dirs: List[Path] = typer.Argument(..., help="work/ 下的书目录"),
    output: Path = typer.Option(Path("output"), "-o", "--output"),
    config: Optional[Path] = typer.Option(Path("config.yaml"), "-c", "--config"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """清空译文后重新翻译并渲染（例如更新了术语表或换了模型）。"""
    _setup_logging(verbose)
    from .io.loaders import BookMeta
    from .models import PageData
    from .pipeline import Pipeline

    cfg = load_config(config)
    for d in book_dirs:
        pipe = Pipeline(cfg, d.parent)
        meta = BookMeta.load(d / "book.json")
        for f in (d / "pages").glob("*.json"):
            page = PageData.load(f)
            for b in page.blocks:
                b.zh = ""
            page.save(f)
        pipe._translate(meta, d)
        pipe.render_book(d, output, meta)


@app.command()
def fonts(
    config: Optional[Path] = typer.Option(Path("config.yaml"), "-c", "--config"),
) -> None:
    """下载默认中文字体到配置的 font_dir。"""
    _setup_logging(False)
    from .fonts import ensure_fonts

    cfg = load_config(config)
    ensure_fonts(Path(cfg.render.font_dir))
    typer.echo(f"Fonts ready in {cfg.render.font_dir}")


@app.command()
def init(directory: Path = typer.Argument(Path("."), help="生成 config.yaml / glossary.yaml 的目录")) -> None:
    """生成示例配置文件。"""
    root = Path(__file__).resolve().parent.parent
    directory.mkdir(parents=True, exist_ok=True)
    for src, dst in (("config.example.yaml", "config.yaml"), ("glossary.example.yaml", "glossary.yaml")):
        target = directory / dst
        if target.exists():
            typer.echo(f"skip existing {target}")
            continue
        shutil.copyfile(root / src, target)
        typer.echo(f"created {target}")


if __name__ == "__main__":
    app()
