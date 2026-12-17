"""Plain data structures shared by every pipeline stage (no heavy dependencies)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BLOCK_TYPES = ("bubble", "caption", "sfx", "art")


@dataclass
class TextLine:
    bbox: list[int]  # [x0, y0, x1, y1]
    text: str
    conf: float = 1.0
    polygon: list[list[int]] | None = None

    @property
    def x0(self) -> int:
        return self.bbox[0]

    @property
    def y0(self) -> int:
        return self.bbox[1]

    @property
    def x1(self) -> int:
        return self.bbox[2]

    @property
    def y1(self) -> int:
        return self.bbox[3]

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Style:
    color: str = "#000000"
    stroke_color: str | None = None
    stroke_width: int = 0
    font_size: int = 24


@dataclass
class TextBlock:
    id: int
    bbox: list[int]
    lines: list[TextLine]
    src: str = ""
    zh: str = ""
    type: str = "bubble"
    style: Style = field(default_factory=Style)
    skip: bool = False  # set true (manually) to keep the original text untouched
    render_box: list[int] | None = None  # optional manual override of the typesetting area


@dataclass
class PageData:
    image: str
    size: list[int]  # [w, h]
    blocks: list[TextBlock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PageData":
        blocks = []
        for b in d.get("blocks", []):
            b = dict(b)
            b["lines"] = [TextLine(**ln) for ln in b.get("lines", [])]
            b["style"] = Style(**b.get("style", {}))
            blocks.append(TextBlock(**b))
        return cls(image=d["image"], size=list(d["size"]), blocks=blocks)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "PageData":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def items_to_translate(self) -> list[TextBlock]:
        return [b for b in self.blocks if not b.skip and b.src.strip()]

    def needs_translation(self) -> bool:
        return any(not b.zh.strip() for b in self.items_to_translate())
