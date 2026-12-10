"""
Module: app.pipelines.novel_pipeline
Description: Text-only NovelTranslationPipeline using unified BaseAIModel + LLMRequest.
             Works seamlessly with both Google Gemini and Local Models (Ollama)!
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.pipelines.base import BaseTranslationPipeline
from app.prompts.novel_prompt import NOVEL_RESPONSE_SCHEMA, _NOVEL_SYSTEM_PROMPT_TEMPLATE
from app.schemas import LLMRequest
from app.utils.json_parser import extract_json_block

logger = logging.getLogger(__name__)


class NovelTranslationPipeline(BaseTranslationPipeline):
    """
    Pipeline dịch Web Novel / Light Novel (Text-only).
    Không còn bị khóa cứng vào `GeminiModel` hay `KeyManager` — bất kỳ model nào
    đăng ký trong `ModelRegistry` (Gemini hoặc Ollama Local) đều dịch Novel được ngay!
    """

    async def translate_chapter(
        self,
        paragraphs: list[str],
        *,
        manga_id: str,
        manga_name: str,
        chapter_number: int,
        model_name: str = "gemini-3.1-flash-lite",
        genre_list: list[str] | None = None,
    ) -> dict[str, Any]:
        genres = genre_list or []
        model = self.resolve_model(model_name)
        chapter_label = f"Novel:{model.provider_name} Ch{chapter_number}"

        logger.info(
            f"[{chapter_label}] START — novel={manga_id!r} | {len(paragraphs)} paragraphs "
            f"| model={model.model_name!r} | genres={genres}"
        )
        t0 = time.perf_counter()

        full_text = "\n\n".join(p.strip() for p in paragraphs if p.strip())
        if not full_text:
            raise ValueError("Novel content trống — không có gì để dịch.")

        # 1. Load Glossary (placeholder)
        glossary_terms = await self.load_glossary(manga_id)

        # 2. Build System Prompt
        system_prompt = model.build_system_prompt(
            _NOVEL_SYSTEM_PROMPT_TEMPLATE,
            genre=genres,
            manga_name=manga_name,
            chapter_number=chapter_number,
            glossary_terms=glossary_terms,
        )

        # 3. Unified LLMRequest (images_base64=[] -> Text-only mode)
        request = LLMRequest(
            system_prompt=system_prompt,
            user_prompt=full_text,
            images_base64=[],
            response_schema=NOVEL_RESPONSE_SCHEMA,
            metadata={"chapter_number": chapter_number},
        )

        response = await model.generate(request)
        if response.error:
            raise RuntimeError(f"[{chapter_label}] AI generation failed: {response.error}")

        raw_response = response.raw_text

        # Strip <think>...</think> nếu dùng reasoning model local
        if "<think>" in raw_response:
            import re
            raw_response = re.sub(r"<think>[\s\S]*?</think>", "", raw_response).strip()

        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError as e:
            try:
                data = json.loads(extract_json_block(raw_response))
            except Exception:
                logger.error(f"[{chapter_label}] Cannot parse novel JSON: {e}\nRaw: {raw_response[:200]}")
                raise RuntimeError(f"Novel response không parse được JSON: {e}")

        # 4. Save Glossary (placeholder)
        if isinstance(data, dict) and data.get("new_terms_discovered"):
            await self.save_glossary(
                manga_id,
                [{"vlm_response": data}],
                glossary_terms,
            )

        translated = data.get("translated_text", "") if isinstance(data, dict) else ""
        elapsed = time.perf_counter() - t0
        logger.info(
            f"[{chapter_label}] DONE — {elapsed:.1f}s | {len(translated)} chars translated"
        )

        return {"translated_text": translated}


novel_pipeline = NovelTranslationPipeline()
