"""Configuration loading (YAML -> pydantic models)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class TranslatorCfg(BaseModel):
    backend: Literal["openai", "google"] = "openai"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 1.3
    context_pages: int = 2
    max_retries: int = 3
    timeout: float = 120


class OcrCfg(BaseModel):
    backend: Literal["rapidocr", "paddle"] = "rapidocr"
    engine: Literal["auto", "torch", "onnxruntime"] = "auto"
    lang: str = "en"
    device: Optional[str] = None
    min_confidence: float = 0.5
    extra: dict[str, Any] = Field(default_factory=dict)


class GroupingCfg(BaseModel):
    line_gap_ratio: float = 0.75
    height_ratio: float = 1.8


class InpaintCfg(BaseModel):
    method: Literal["auto", "fill", "lama"] = "auto"
    uniform_std_threshold: float = 12
    lama_max_side: int = 1024
    device: Optional[str] = None


class RenderCfg(BaseModel):
    font_dir: str = "fonts"
    font: str = "SourceHanSansSC-Bold.otf"
    sfx_font: str = "ZCOOLKuaiLe-Regular.ttf"
    match_style: bool = True
    min_font_size: int = 12
    max_font_scale: float = 1.0
    line_spacing: float = 1.15
    expand_bubble: bool = True


class WebtoonCfg(BaseModel):
    tile_height: int = 2000
    overlap: int = 200


class IoCfg(BaseModel):
    pdf_dpi: int = 200
    jpeg_quality: int = 92


class Config(BaseModel):
    translator: TranslatorCfg = Field(default_factory=TranslatorCfg)
    ocr: OcrCfg = Field(default_factory=OcrCfg)
    grouping: GroupingCfg = Field(default_factory=GroupingCfg)
    inpaint: InpaintCfg = Field(default_factory=InpaintCfg)
    render: RenderCfg = Field(default_factory=RenderCfg)
    webtoon: WebtoonCfg = Field(default_factory=WebtoonCfg)
    io: IoCfg = Field(default_factory=IoCfg)
    glossary: Optional[str] = None


def load_config(path: Path | None) -> Config:
    if path is None or not Path(path).exists():
        if path is not None:
            log.warning("Config %s not found, using defaults", path)
        return Config()
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = Config.model_validate(data)
    if cfg.glossary:
        g = Path(cfg.glossary)
        if not g.is_absolute():
            g = path.parent / g
        cfg.glossary = str(g)
    if cfg.render.font_dir:
        fd = Path(cfg.render.font_dir)
        if not fd.is_absolute():
            cfg.render.font_dir = str(path.parent / fd)
    return cfg
