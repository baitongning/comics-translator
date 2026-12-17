"""Free Google Translate backend (via deep-translator). Lower quality, no API key needed."""

from __future__ import annotations

import logging
import re

from .base import Context, Glossary, Item, TranslationCache, Translator

log = logging.getLogger(__name__)


def to_sentence_case(text: str) -> str:
    """ALL-CAPS comic lettering translates badly; convert to sentence case first."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.8:
        return text
    low = text.lower()
    low = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), low)
    low = re.sub(r"\bi\b", "I", low)
    return low


class GoogleFreeTranslator(Translator):
    name = "google"

    def __init__(self, glossary: Glossary, cache: TranslationCache | None = None):
        super().__init__(glossary, cache)
        from deep_translator import GoogleTranslator

        self.gt = GoogleTranslator(source="en", target="zh-CN")

    def _translate(self, items: list[Item], context: Context, terms: dict[str, str]) -> dict[int, str]:
        # Protect glossary terms with placeholders that Google leaves untouched.
        ordered = sorted(terms.items(), key=lambda kv: -len(kv[0]))
        out: dict[int, str] = {}
        for it in items:
            text = to_sentence_case(it["text"])
            mapping = {}
            for idx, (src, dst) in enumerate(ordered):
                ph = f"ZQX{idx}Q"
                new = re.sub(r"(?<![A-Za-z])" + re.escape(src) + r"(?![A-Za-z])", ph, text, flags=re.IGNORECASE)
                if new != text:
                    mapping[ph] = dst
                    text = new
            try:
                zh = self.gt.translate(text) or ""
            except Exception as e:
                log.warning("Google translate failed for %r: %s", text, e)
                continue
            for ph, dst in mapping.items():
                zh = zh.replace(ph, dst)
            out[int(it["id"])] = zh
        return out
