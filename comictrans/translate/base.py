"""Translator interface, glossary and persistent cache."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

# One item to translate: {"id": int, "type": str, "text": str}
Item = dict[str, Any]
# Previously translated context: [{"src": str, "zh": str}]
Context = list[dict[str, str]]


class Glossary:
    def __init__(self, terms: dict[str, str] | None = None):
        self.terms = {str(k): str(v) for k, v in (terms or {}).items()}

    @classmethod
    def load(cls, path: str | Path | None) -> "Glossary":
        if not path or not Path(path).exists():
            return cls()
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Glossary must be a mapping: {path}")
        return cls(data)

    def relevant(self, texts: list[str]) -> dict[str, str]:
        """Subset of terms that occur (case-insensitively, as whole words) in the texts."""
        joined = "\n".join(texts)
        out = {}
        for src, dst in self.terms.items():
            if re.search(r"(?<![A-Za-z])" + re.escape(src) + r"(?![A-Za-z])", joined, re.IGNORECASE):
                out[src] = dst
        return out


class TranslationCache:
    """SQLite key/value cache so reruns never pay for the same request twice."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.conn.commit()

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class Translator(ABC):
    name = "base"

    def __init__(self, glossary: Glossary, cache: TranslationCache | None = None):
        self.glossary = glossary
        self.cache = cache

    def cache_identity(self) -> list[Any]:
        """Anything that changes the output (model, prompt version...)."""
        return [self.name]

    def translate_page(self, items: list[Item], context: Context) -> dict[int, str]:
        if not items:
            return {}
        terms = self.glossary.relevant([it["text"] for it in items])
        key = None
        if self.cache is not None:
            key = TranslationCache.make_key(self.cache_identity(), items, terms)
            hit = self.cache.get(key)
            if hit is not None:
                return {int(k): v for k, v in hit.items()}
        result = self._translate(items, context, terms)
        if self.cache is not None and key is not None and all(result.get(it["id"]) is not None for it in items):
            self.cache.set(key, {str(k): v for k, v in result.items()})
        return result

    @abstractmethod
    def _translate(self, items: list[Item], context: Context, terms: dict[str, str]) -> dict[int, str]:
        ...


def create_translator(cfg, glossary: Glossary, cache: TranslationCache | None) -> Translator:
    if cfg.backend == "openai":
        from .openai_compat import OpenAICompatTranslator

        return OpenAICompatTranslator(cfg, glossary, cache)
    if cfg.backend == "google":
        from .google_free import GoogleFreeTranslator

        return GoogleFreeTranslator(glossary, cache)
    raise ValueError(f"Unknown translator backend: {cfg.backend}")
