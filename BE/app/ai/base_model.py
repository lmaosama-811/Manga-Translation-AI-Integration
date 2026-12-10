"""
Module: app.ai.base_model
Description: Defines the abstract BaseAIModel class with a unified LLMRequest/LLMResponse
             contract, polymorphic batch feeding (`generate_batch`), and a generic prompt renderer.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Callable

from app.prompts.image_main_prompt import SYSTEM_PROMPT
from app.prompts.SKILLS import load_skill
from app.schemas import ExecutionMode, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

# Default manga user prompt shared across VLM providers when translating an annotated manga page
DEFAULT_MANGA_USER_PROMPT = (
    "Please perform OCR, translate this manga page to Vietnamese, and classify each speech "
    "bubble background as 'clr' (1 for white, 2 for complex/screentone, 3 for black). "
    "Return strictly a JSON list complying with the system instructions."
)


class BaseAIModel(ABC):
    """
    Abstract base class cho mọi AI Model Provider (Cloud VLM/LLM & Local VLM/LLM).

    Mỗi concrete subclass chịu trách nhiệm:
      1. Quản lý tài nguyên đặc thù của riêng nó (ví dụ: GeminiModel tự quản lý KeyManager/KeyPool;
         OllamaModel tự quản lý GPU Concurrency Semaphore).
      2. Cài đặt `generate(request: LLMRequest) -> LLMResponse` cho 1 đơn vị request.
      3. Tùy chọn override `generate_batch(...)` để điều phối luồng feed song song/tuần tự
         tối ưu nhất cho hạ tầng của model đó.
    """

    provider_name: str = "base"
    provider_label: str = "Base Provider"

    def __init__(self, model_name: str):
        self.model_name = model_name

    # ------------------------------------------------------------------
    # Prompt rendering helper
    # ------------------------------------------------------------------

    @classmethod
    def build_system_prompt(
        cls,
        template: str = SYSTEM_PROMPT,
        genre: list[str] | None = None,
        manga_name: str = "",
        chapter_number: int = 0,
        glossary_terms: list[tuple[str, str]] | None = None,
    ) -> str:
        """
        Generic prompt renderer — nhận bất kỳ template nào và inject context.

        Placeholders hỗ trợ:
          {{MANGA_TITLE}}     — tên bộ truyện
          {{CHAPTER_NUMBER}}  — số chapter hiện tại
          {{GENRE_SKILL}}     — skill text theo thể loại
          {{GLOSSARY_BLOCK}}  — bảng thuật ngữ chuyên ngành (placeholder)
        """
        genre_list = genre or []
        genre_skill = "\n".join(s for g in genre_list if (s := load_skill(g))) if genre_list else ""

        if glossary_terms:
            lines = [
                "═══════════════════════════════════════════════",
                "SERIES LORE & POWER-SYSTEM GLOSSARY",
                "═══════════════════════════════════════════════",
                "Apply the following standardized translations for this series' unique lore and power concepts.",
                "If a term below has multiple translation options separated by commas or slashes,",
                "choose ONLY the single most contextually appropriate one — do NOT concatenate them all.",
                "",
            ]
            for source, target in glossary_terms:
                lines.append(f'- "{source}" → "{target}"')
            glossary_block = "\n".join(lines)
        else:
            glossary_block = ""

        prompt = template
        prompt = prompt.replace("{{MANGA_TITLE}}", manga_name or "Unknown")
        prompt = prompt.replace("{{CHAPTER_NUMBER}}", str(chapter_number) if chapter_number else "?")
        prompt = prompt.replace(
            "{{GENRE_SKILL}}",
            genre_skill or "Không có skill thể loại.",
        )
        prompt = prompt.replace("{{GLOSSARY_BLOCK}}", glossary_block)
        return prompt

    # ------------------------------------------------------------------
    # Core generation contract
    # ------------------------------------------------------------------

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Thực thi 1 request đơn lẻ (có thể là multimodal nếu request.images_base64 khác rỗng,
        hoặc text-only nếu request.images_base64 rỗng).
        """
        ...

    async def generate_batch(
        self,
        requests: list[LLMRequest],
        mode: ExecutionMode | str = ExecutionMode.ASYNC,
        chapter_label: str = "Batch",
        on_item_done: Callable[[int, LLMResponse], None] | None = None,
    ) -> list[LLMResponse]:
        """
        Feed một danh sách LLMRequest vào model theo chế độ `mode` (sync / async / rich).

        Mặc định trên BaseAIModel: thực thi tuần tự từng request qua `self.generate()`.
        Các subclass (GeminiModel, OllamaModel,...) override hàm này để cung cấp cơ chế
        song song phù hợp (Key Pool Queue vs Local GPU Semaphore).
        """
        results: list[LLMResponse] = []
        for idx, req in enumerate(requests):
            t0 = time.perf_counter()
            try:
                resp = await self.generate(req)
            except Exception as err:
                logger.error(f"[{chapter_label}|item#{idx}] Generation error: {err}")
                resp = LLMResponse(
                    raw_text="",
                    model_used=self.model_name,
                    latency=time.perf_counter() - t0,
                    error=str(err),
                    metadata=req.metadata,
                )
            results.append(resp)
            if on_item_done is not None:
                on_item_done(idx, resp)
        return results

    # ------------------------------------------------------------------
    # Optional telemetry & discovery hooks
    # ------------------------------------------------------------------

    def reset_stats(self) -> None:
        """Hook tùy chọn: reset bộ đếm thống kê trước mỗi chapter."""
        pass

    def log_stats(self, label: str) -> None:
        """Hook tùy chọn: ghi log thống kê tài nguyên sau mỗi chapter."""
        pass

    @classmethod
    def list_models(cls) -> list[dict[str, str]]:
        """Trả về danh sách các model được khai báo của provider này cho FE."""
        return []
