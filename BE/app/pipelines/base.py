"""
Module: app.pipelines.base
Description: Abstract BaseTranslationPipeline providing shared glossary hooks
             (placeholder-ready) and model resolution via ModelRegistry.
"""

from __future__ import annotations

import logging
from abc import ABC

from app.ai import BaseAIModel, get_ai_model
from app.services.glossary_service import (
    aggregate_and_save_glossary as _aggregate_and_save_glossary,
    load_glossary_for_manga as _load_glossary_for_manga,
)

logger = logging.getLogger(__name__)


class BaseTranslationPipeline(ABC):
    """
    Base class cho mọi pipeline dịch (Manga, Novel, ...).
    Cung cấp sẵn bước resolve AI Model từ `ModelRegistry` (không phụ thuộc Gemini/KeyManager)
    và các hook Glossary (placeholder hiện có).
    """

    def resolve_model(self, model_name: str) -> BaseAIModel:
        return get_ai_model(model_name)

    async def load_glossary(self, manga_id: str) -> list[tuple[str, str]]:
        """Placeholder hook: load glossary terms cho bộ truyện (trả [] nếu chưa có)."""
        return await _load_glossary_for_manga(manga_id)

    async def save_glossary(
        self,
        manga_id: str,
        vlm_results_dicts: list[dict],
        existing_glossary: list[tuple[str, str]],
    ) -> int:
        """Placeholder hook: gom và lưu từ mới phát hiện sau khi dịch xong chapter."""
        return await _aggregate_and_save_glossary(manga_id, vlm_results_dicts, existing_glossary)
