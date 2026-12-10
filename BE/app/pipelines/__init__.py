"""
Package: app.pipelines
Description: Core translation pipelines & execution strategies (decoupled from FastAPI routes).
"""

from app.pipelines.base import BaseTranslationPipeline
from app.pipelines.manga_pipeline import MangaTranslationPipeline, manga_pipeline
from app.pipelines.novel_pipeline import NovelTranslationPipeline, novel_pipeline
from app.pipelines.strategies import (
    AsyncMangaStrategy,
    JobContext,
    NovelStrategy,
    RichMangaStrategy,
    STRATEGY_MAP,
    SyncMangaStrategy,
    TranslationStrategy,
    get_strategy,
)

__all__ = [
    "BaseTranslationPipeline",
    "MangaTranslationPipeline",
    "manga_pipeline",
    "NovelTranslationPipeline",
    "novel_pipeline",
    "JobContext",
    "TranslationStrategy",
    "NovelStrategy",
    "AsyncMangaStrategy",
    "SyncMangaStrategy",
    "RichMangaStrategy",
    "STRATEGY_MAP",
    "get_strategy",
]
