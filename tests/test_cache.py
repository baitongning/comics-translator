"""Tests for glossary matching, SQLite translation cache, and response parsing."""

from pathlib import Path

from comictrans.translate.base import Glossary, TranslationCache, Translator
from comictrans.translate.google_free import to_sentence_case
from comictrans.translate.openai_compat import parse_translations


class _DummyTranslator(Translator):
    name = "dummy"

    def __init__(self, glossary: Glossary, cache: TranslationCache | None = None, fail_id: int | None = None):
        super().__init__(glossary, cache)
        self.calls = 0
        self.fail_id = fail_id

    def _translate(self, items, context, terms):
        self.calls += 1
        return {
            it["id"]: f"译:{it['text']}"
            for it in items
            if it["id"] != self.fail_id
        }


def test_glossary_relevant_whole_word_case_insensitive():
    g = Glossary({"Spider-Man": "蜘蛛侠", "May": "梅姨", "Peter Parker": "彼得·帕克"})
    rel = g.relevant(["SPIDER-MAN, maybe ask peter parker!"])
    assert rel == {"Spider-Man": "蜘蛛侠", "Peter Parker": "彼得·帕克"}
    assert "May" not in rel  # must not match substring inside "maybe"


def test_translation_cache_hits_and_skips_partial(tmp_path: Path):
    cache = TranslationCache(tmp_path / "cache.sqlite")
    try:
        items = [{"id": 0, "type": "bubble", "text": "HELLO"}, {"id": 1, "type": "sfx", "text": "BOOM"}]
        t = _DummyTranslator(Glossary(), cache)
        res1 = t.translate_page(items, context=[])
        res2 = t.translate_page(items, context=[])
        assert res1 == res2 == {0: "译:HELLO", 1: "译:BOOM"}
        assert t.calls == 1

        # Changing glossary term changes cache key -> calls backend again.
        t2 = _DummyTranslator(Glossary({"HELLO": "你好"}), cache)
        t2.translate_page(items, context=[])
        assert t2.calls == 1

        # Partial failure is NOT cached.
        t3 = _DummyTranslator(Glossary(), cache, fail_id=1)
        items2 = [{"id": 0, "type": "bubble", "text": "ONE"}, {"id": 1, "type": "bubble", "text": "TWO"}]
        assert t3.translate_page(items2, context=[]) == {0: "译:ONE"}
        assert t3.translate_page(items2, context=[]) == {0: "译:ONE"}
        assert t3.calls == 2
    finally:
        cache.close()


def test_parse_translations_variants():
    assert parse_translations('{"translations": [{"id": 0, "zh": "你好"}, {"id": 1, "zh": ""}]}') == {0: "你好", 1: ""}
    fenced = 'Here is JSON:\n```json\n{"translations": [{"id": 2, "zh": "砰！"}]}\n```'
    assert parse_translations(fenced) == {2: "砰！"}
    assert parse_translations('{"0": "第一句", "1": "第二句"}') == {0: "第一句", 1: "第二句"}


def test_to_sentence_case():
    assert to_sentence_case("WHERE DO YOU THINK I AM? STOP!") == "Where do you think I am? Stop!"
    assert to_sentence_case("Already Mixed Case.") == "Already Mixed Case."


def test_example_config_and_glossary():
    import importlib.util

    if not all(importlib.util.find_spec(m) for m in ("yaml", "pydantic")):
        return

    from comictrans.config import load_config

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config.example.yaml")
    assert cfg.translator.backend == "openai"
    assert cfg.translator.base_url == "https://api.deepseek.com"
    assert cfg.translator.model == "deepseek-chat"
    assert Path(cfg.render.font_dir).is_absolute()

    g = Glossary.load(root / "glossary.example.yaml")
    assert g.terms.get("Spider-Man") == "蜘蛛侠"
