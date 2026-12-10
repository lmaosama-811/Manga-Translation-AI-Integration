"""
Module: app.schemas
Description: SQLModel table definitions & AI/Pipeline Data Transfer Objects (DTOs)
             cho dự án manga-image-translator.

Sections:
  1. Database Tables (SQLModel):
     - Manga           : Thông tin tổng quan của từng bộ truyện.
     - GlossaryTerm    : Thuật ngữ chuyên ngành / thế giới quan riêng của từng bộ truyện.
  2. AI & Pipeline Contracts (Pydantic / Dataclasses):
     - ExecutionMode           : Chế độ thực thi (async, sync, rich, novel).
     - LLMRequest / LLMResponse: Hợp đồng chuẩn giao tiếp với mọi AI Model (Cloud & Local).
     - RenderRegion            : Đối tượng biên giới chuẩn cho Phase 2 (Inpainting + Rendering).
     - PageTranslationArtifact : Kết quả chuẩn của Phase 1 trước khi đưa vào Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum as PyEnum
from typing import Any, Optional

import numpy as np
# pyrefly: ignore [missing-import]
from pydantic import BaseModel as PydanticBaseModel, Field as PydanticField
# pyrefly: ignore [missing-import]
from sqlmodel import SQLModel, Field
# pyrefly: ignore [missing-import]
from sqlalchemy import UniqueConstraint


# ===========================================================================
# 1. Database Enums & Tables (SQLModel)
# ===========================================================================

class MangaStatus(str, PyEnum):
    ONGOING   = "ONGOING"
    COMPLETED = "COMPLETED"
    DROP      = "DROP"


class Manga(SQLModel, table=True):
    __tablename__ = "mangas"

    id:              int | None     = Field(default=None, primary_key=True)
    name:            str
    name_slug:       str | None     = Field(default=None, index=True)   # chuẩn hóa để lookup
    manga_id:        str            = Field(unique=True, index=True)
    latest_chapter:  int | None     = None
    status:          MangaStatus    = MangaStatus.ONGOING


class GlossaryTerm(SQLModel, table=True):
    """
    Thuật ngữ chuyên ngành / hệ thống sức mạnh / thế giới quan hư cấu
    riêng của từng bộ truyện, dùng để duy trì cách dịch nhất quán
    xuyên suốt các chapter.
    """
    __tablename__ = "glossary_terms"
    __table_args__ = (
        UniqueConstraint("manga_id", "source_term", name="uq_glossary_manga_source"),
    )

    id:          int | None = Field(default=None, primary_key=True)
    manga_id:    str        = Field(index=True)          # Canonical ID từ anilist (ví dụ: al_136)
    source_term: str        = Field(index=True)          # Từ gốc (ví dụ: "Nen", "Domain Expansion")
    target_term: str                                     # Bản dịch (ví dụ: "Niệm", "Bành Trướng Lãnh Địa")


# ===========================================================================
# 2. AI & Pipeline DTOs / Contracts (Open-Closed Boundary)
# ===========================================================================

class ExecutionMode(str, PyEnum):
    ASYNC = "async"
    SYNC  = "sync"
    RICH  = "rich"
    NOVEL = "novel"


class LLMRequest(PydanticBaseModel):
    """
    Hợp đồng dữ liệu đầu vào thống nhất cho mọi model (Gemini, Ollama, vLLM,...).
    - images_base64 rỗng     -> Text-only generation (ví dụ: Novel).
    - images_base64 có phần tử -> Multimodal VLM generation (ví dụ: Manga page).
    """
    system_prompt:   str
    user_prompt:     str
    images_base64:   list[str]            = PydanticField(default_factory=list)
    response_schema: dict[str, Any] | None = None
    metadata:        dict[str, Any]       = PydanticField(default_factory=dict)


class LLMResponse(PydanticBaseModel):
    """
    Hợp đồng dữ liệu đầu ra thống nhất từ tầng AI Model.
    """
    raw_text:   str = ""
    model_used: str = ""
    latency:    float = 0.0
    error:      str | None = None
    metadata:   dict[str, Any] = PydanticField(default_factory=dict)


@dataclass(slots=True)
class RenderRegion:
    """
    Đối tượng biên giới chuẩn truyền sang Phase 2 (Inpainting & Text Rendering).
    Tương thích 100% với interface mà generate_mask(), inpaint_image(),
    get_best_render_area() và draw_text() yêu cầu.
    """
    xyxy:                  np.ndarray              # mutable int32 [x1, y1, x2, y2]
    bubble_xyxy:           np.ndarray | None
    text_class:            str                     # 'text_bubble' | 'text_free'
    translation:           str
    alignment:             str                     # 'center' | 'left'
    font_color:            tuple[int, int, int]
    min_font_size:         int = 10
    max_font_size:         int = 24
    source_lang_direction: str = "horizontal"


@dataclass(slots=True)
class PageTranslationArtifact:
    """
    Anti-Corruption Layer: Đầu ra chuẩn duy nhất của Phase 1 (Pre-Render Pipeline)
    trước khi bước vào Phase 2 (Inpainting + Rendering).
    Phase 2 hoàn toàn không cần biết Phase 1 dùng Gemini, Ollama hay bất kỳ model nào.
    """
    page_index:          int
    orig_image:          Any = None                # PIL.Image.Image
    vlm_response:        dict[str, Any] = field(default_factory=dict)
    model_used:          str = ""
    detected_blocks:     list[Any] = field(default_factory=list)
    t_image_compression: float = 0.0
    t_vlm_api_call:      float = 0.0
    error:               str | None = None

    def to_legacy_dict(self) -> dict[str, Any]:
        """Hỗ trợ tương thích ngược cho các hàm aggregator/helper nhận dict."""
        if self.error:
            return {"page_index": self.page_index, "error": self.error}
        return {
            "page_index":          self.page_index,
            "orig_image":          self.orig_image,
            "vlm_response":        self.vlm_response,
            "model_used":          self.model_used,
            "detected_blocks":     self.detected_blocks,
            "t_image_compression": self.t_image_compression,
            "t_vlm_api_call":      self.t_vlm_api_call,
            "error":               None,
        }
