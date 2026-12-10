"""
Module: app.pipelines.strategies
Description: Strategy Pattern cho các job dịch chapter từ Chrome Extension & Mobile Scraper.

Các Strategy gọi trực tiếp xuống `app.pipelines.manga_pipeline` và `app.pipelines.novel_pipeline`
thay vì gọi ngược lên FastAPI route `app.api.routes.translate` -> xóa bỏ hoàn toàn circular import!

Hỗ trợ cả Cloud Model (Gemini) lẫn Local Model (Ollama):
  - `AsyncMangaStrategy`: chạy song song (`ExecutionMode.ASYNC`).
      * Với Gemini: GeminiModel tự ép `gemini-3.1-flash-lite` + Key Pool Queue để tiết kiệm token.
      * Với Local Model (Ollama): chạy song song theo đúng model local user đã chọn với GPU Semaphore!
  - `SyncMangaStrategy` : chạy tuần tự (`ExecutionMode.SYNC`) với model user chọn.
  - `RichMangaStrategy` : chạy tốc độ cao (`ExecutionMode.RICH`) với model user chọn.
  - `NovelStrategy`     : dịch text-only với model user chọn (Gemini hoặc Ollama).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

from app.pipelines.manga_pipeline import manga_pipeline
from app.pipelines.novel_pipeline import novel_pipeline
from app.schemas import ExecutionMode

logger = logging.getLogger(__name__)


@dataclass
class JobContext:
    """Túi dữ liệu truyền từ scrape endpoint vào Strategy."""
    payload:        object
    job:            dict
    manga_id:       str
    display_name:   str
    chapter_number: int
    manga_imgs:     list = field(default_factory=list)
    paragraphs:     list = field(default_factory=list)


class TranslationStrategy(ABC):
    """Interface chung cho mọi chế độ thực thi job dịch."""

    @abstractmethod
    async def execute(self, ctx: JobContext) -> dict:
        ...


class NovelStrategy(TranslationStrategy):
    """mode='novel' — Text-only pipeline (hỗ trợ cả Gemini lẫn Ollama Local)."""

    async def execute(self, ctx: JobContext) -> dict:
        job     = ctx.job
        payload = ctx.payload

        job["status"] = "translating"
        result = await novel_pipeline.translate_chapter(
            ctx.paragraphs,
            manga_id=ctx.manga_id,
            manga_name=ctx.display_name,
            chapter_number=ctx.chapter_number,
            model_name=payload.model,
            genre_list=payload.genre_list,
        )

        job["novel_text"]       = result["translated_text"]
        job["total_pages"]      = 1
        job["translated_pages"] = 1
        return result


class _BaseMangaStrategy(TranslationStrategy):
    """Base strategy chia sẻ bước download ảnh cho mọi chế độ dịch Manga."""

    execution_mode: ExecutionMode = ExecutionMode.ASYNC

    async def execute(self, ctx: JobContext) -> dict:
        from app.api.routes.scrape import download_all_images

        job     = ctx.job
        payload = ctx.payload

        # ── Step 1: Download images ──
        job["status"] = "downloading"
        images_bytes = await download_all_images(
            ctx.manga_imgs,
            cookies=payload.cookies,
            user_agent=payload.user_agent,
            page_url=payload.metadata.url,
        )
        if not images_bytes:
            raise RuntimeError("Không download được ảnh (hotlink blocked hoặc URL hết hạn?)")

        # ── Step 2: Run MangaTranslationPipeline ──
        job["status"]      = "translating"
        job["total_pages"] = len(images_bytes)

        def _on_page_ready(page_index: int, preview_url: str) -> None:
            job["pages"].append({"page_index": page_index, "preview_url": preview_url})
            job["translated_pages"] = len(job["pages"])

        return await manga_pipeline.translate_chapter(
            images_bytes,
            manga_id=ctx.manga_id,
            manga_name=ctx.display_name,
            chapter_number=ctx.chapter_number,
            mode=self.execution_mode,
            model_name=payload.model,
            genre_list=payload.genre_list,
            on_page_ready=_on_page_ready,
        )


class AsyncMangaStrategy(_BaseMangaStrategy):
    """mode='async' — Song song (Gemini tự khóa flash-lite tiết kiệm token; Local chạy GPU Semaphore)."""
    execution_mode = ExecutionMode.ASYNC


class SyncMangaStrategy(_BaseMangaStrategy):
    """mode='sync' — Tuần tự từng trang với model được chọn."""
    execution_mode = ExecutionMode.SYNC


class RichMangaStrategy(_BaseMangaStrategy):
    """mode='rich' — Tốc độ cao (Pro Key Pool cho Gemini / GPU Semaphore cho Local)."""
    execution_mode = ExecutionMode.RICH


STRATEGY_MAP: dict[str, TranslationStrategy] = {
    "novel": NovelStrategy(),
    "async": AsyncMangaStrategy(),
    "sync":  SyncMangaStrategy(),
    "rich":  RichMangaStrategy(),
}


def get_strategy(mode: str) -> TranslationStrategy:
    strategy = STRATEGY_MAP.get(mode)
    if strategy is None:
        logger.warning(f"[Strategy] Mode không nhận ra: {mode!r} — fallback về 'async'")
        strategy = STRATEGY_MAP["async"]
    return strategy
