"""Download the default open-source fonts."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_FONTS: dict[str, list[str]] = {
    # Source Han Sans SC (= Noto Sans CJK SC), SIL OFL
    "SourceHanSansSC-Bold.otf": [
        "https://github.com/adobe-fonts/source-han-sans/raw/release/OTF/SimplifiedChinese/SourceHanSansSC-Bold.otf",
        "https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf",
    ],
    # ZCOOL KuaiLe, SIL OFL
    "ZCOOLKuaiLe-Regular.ttf": [
        "https://github.com/google/fonts/raw/main/ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf",
    ],
}


def ensure_fonts(font_dir: Path, names: list[str] | None = None) -> None:
    font_dir.mkdir(parents=True, exist_ok=True)
    for name in names or list(DEFAULT_FONTS):
        path = font_dir / name
        if path.exists() and path.stat().st_size > 0:
            continue
        urls = DEFAULT_FONTS.get(name)
        if not urls:
            log.warning("Font %s not found in %s and no download URL known", name, font_dir)
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        last_err: Exception | None = None
        for url in urls:
            try:
                log.info("Downloading font %s from %s", name, url)
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(path)
                last_err = None
                break
            except Exception as e:
                last_err = e
                log.warning("Failed downloading %s from %s: %s", name, url, e)
                if tmp.exists():
                    tmp.unlink()
        if last_err is not None:
            raise RuntimeError(f"Could not download font {name}: {last_err}") from last_err
