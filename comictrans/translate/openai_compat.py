"""Translator for any OpenAI-compatible chat API (DeepSeek, OpenAI, Qwen, Ollama, ...)."""

from __future__ import annotations

import json
import logging
import os
import re
import time

from .base import Context, Glossary, Item, TranslationCache, Translator

log = logging.getLogger(__name__)

PROMPT_VERSION = 2

SYSTEM_PROMPT = """你是专业的漫画汉化译者，负责把英文漫画文本翻译成简体中文。
要求：
1. 译文口语化、自然流畅，符合中文漫画对白习惯，保留角色的语气与情绪（感叹、迟疑、口吃、拖长音等）。统一使用中文标点和中文弯引号“”，不要使用英文直引号"。
2. 英文漫画习惯全大写排版，这不代表喊叫；请根据标点和语境判断语气。
3. type 字段含义：bubble=对白气泡，caption=旁白框，sfx=拟声词/音效，art=画面中的文字（招牌、标题、屏幕等）。
   拟声词请译为常见、简短的中文拟声词（如“砰！”“轰——”“咔嚓”“咚”“叮”），避免使用生僻字。
4. 译文尽量简洁，长度与原文相近，便于嵌回气泡。
5. 严格遵守 glossary（术语表）中的固定译法，并保持同一角色/组织名全书一致。
6. context 是前文已翻译的内容，请结合上下文准确判断人物性别、称呼与关系（如前夫/前妻、你/您）并保持剧情连贯，但不要翻译 context 本身。
7. 若某条文本明显是 OCR 误检噪点（如孤立字母/数字 O/C/A/1、无意义碎片）、扫图组水印、条形码数字、或残缺到只剩半截的艺术字/封面刊头，zh 必须返回空字符串 ""（程序会自动保留原图不擦除）。
8. 只输出 JSON，格式：{"translations": [{"id": 0, "zh": "译文"}]}，id 与输入一一对应，不要遗漏。"""


class OpenAICompatTranslator(Translator):
    name = "openai"

    def __init__(self, cfg, glossary: Glossary, cache: TranslationCache | None = None):
        super().__init__(glossary, cache)
        from openai import OpenAI

        api_key = os.environ.get(cfg.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable {cfg.api_key_env} is not set. "
                "Put your API key there (in Colab: Secrets -> LLM_API_KEY)."
            )
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key=api_key, timeout=cfg.timeout)

    def cache_identity(self) -> list:
        return [self.name, self.cfg.base_url, self.cfg.model, PROMPT_VERSION]

    def _translate(self, items: list[Item], context: Context, terms: dict[str, str]) -> dict[int, str]:
        payload = {"glossary": terms, "context": context, "items": items}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        wanted = {int(it["id"]) for it in items}
        result: dict[int, str] = {}
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=self.cfg.temperature,
                    response_format={"type": "json_object"},
                )
                content = resp.choices[0].message.content or ""
                result.update(parse_translations(content))
                missing = wanted - set(result)
                if not missing:
                    return {i: result[i] for i in wanted}
                last_err = ValueError(f"missing ids {sorted(missing)}")
                log.warning("Translation response missing ids %s (attempt %d)", sorted(missing), attempt + 1)
            except Exception as e:  # network / API / JSON errors
                last_err = e
                log.warning("Translation request failed (attempt %d): %s", attempt + 1, e)
            time.sleep(2 ** attempt)
        if result:
            log.warning("Giving up on ids %s: %s", sorted(wanted - set(result)), last_err)
            return result
        raise RuntimeError(f"Translation failed after {self.cfg.max_retries} attempts: {last_err}")


def parse_translations(content: str) -> dict[int, str]:
    """Parse {"translations": [{"id":..,"zh":..}]} (tolerates code fences / extra text)."""
    content = content.strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if not m:
            raise
        data = json.loads(m.group(0))
    rows = data.get("translations", data) if isinstance(data, dict) else data
    out: dict[int, str] = {}
    if isinstance(rows, dict):  # {"0": "..."} style
        for k, v in rows.items():
            if str(k).isdigit():
                out[int(k)] = str(v)
        return out
    for row in rows or []:
        if isinstance(row, dict) and "id" in row:
            out[int(row["id"])] = str(row.get("zh", "") or "")
    return out
