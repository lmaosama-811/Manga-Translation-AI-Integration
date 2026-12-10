"""
Module: app.ai.providers.gemini.model
Description: Google Gemini HTTP client & BaseAIModel implementation.
             Toàn bộ quản lý key nằm ở `key_manager.py` và logic fallback/batch nằm ở `fallback.py`,
             giúp file model chính cực kỳ gọn nhẹ và dễ đọc.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx

from app.ai.base_model import BaseAIModel
from app.ai.providers.gemini.fallback import (
    run_batch_async_queue,
    run_batch_rich,
    run_batch_sync,
    run_single_with_fallback,
)
from app.ai.providers.gemini.key_manager import KeyManager
from app.ai.registry import ModelRegistry
from app.schemas import ExecutionMode, LLMRequest, LLMResponse

GEMINI_MODEL_DESCRIPTORS = [
    {"value": "gemini-3.5-flash",      "label": "Gemini 3.5 Flash — Cân bằng (Khuyên dùng)"},
    {"value": "gemini-3.1-flash-lite", "label": "Gemini 3.1 Flash Lite — Nhanh nhất"},
    {"value": "gemini-2.5-flash",      "label": "Gemini 2.5 Flash — Ổn định"},
]

GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "translations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "bubble_id": {
                        "type": "INTEGER",
                        "description": (
                            "Số thứ tự màu đỏ in ở góc trên bên trái của bong bóng thoại "
                            "(bắt đầu từ 1). Đọc chính xác con số nhìn thấy trên ảnh."
                        ),
                    },
                    "text_vi": {
                        "type": "STRING",
                        "description": "Bản dịch tiếng Việt tự nhiên của bong bóng thoại.",
                    },
                    "clr": {
                        "type": "INTEGER",
                        "description": "Clean action: 1 (white bubble), 2 (screentone/complex), 3 (black bubble).",
                    },
                },
                "required": ["bubble_id", "text_vi", "clr"],
            },
        },
        "has_dialogue": {
            "type": "BOOLEAN",
            "description": "True if there is dialogue on the page, False otherwise.",
        },
    },
    "required": ["translations", "has_dialogue"],
}


@ModelRegistry.register("gemini", prefixes=("gemini",))
class GeminiModel(BaseAIModel):
    """
    Google Gemini AI Provider.
    Ủy quyền quản lý Key cho `KeyManager` và điều phối fallback/batch cho `fallback.py`.
    """

    provider_name: str = "gemini"
    provider_label: str = "Google Gemini (Cloud)"

    def __init__(self, model_name: str = "gemini-3.1-flash-lite", api_key: str | None = None):
        super().__init__(model_name)
        self._explicit_api_key = api_key

    @classmethod
    def get_key_manager(cls) -> KeyManager:
        return KeyManager()

    @classmethod
    def reset_daily_quota(cls) -> int:
        """Entrypoint cho Celery Beat periodic task để reset quota hàng ngày."""
        return cls.get_key_manager().reset_daily_tracking()

    def reset_stats(self) -> None:
        self.get_key_manager().reset_stats()

    def log_stats(self, label: str) -> None:
        self.get_key_manager().log_stats(label)

    @classmethod
    def list_models(cls) -> list[dict[str, str]]:
        return list(GEMINI_MODEL_DESCRIPTORS)

    # ------------------------------------------------------------------
    # Pure HTTP Call
    # ------------------------------------------------------------------

    @staticmethod
    async def _call_http(
        *,
        api_key: str,
        model_name: str,
        request: LLMRequest,
    ) -> str:
        """Gửi 1 HTTP POST tới Google Generative Language API (hỗ trợ cả VLM và Text-only)."""
        if not api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY khi gọi Gemini API.")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )

        parts: list[dict[str, Any]] = [{"text": request.user_prompt}]
        for img_b64 in request.images_base64:
            parts.append({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": img_b64,
                }
            })

        schema = request.response_schema
        if schema is None and request.images_base64:
            schema = GEMINI_RESPONSE_SCHEMA

        gen_config: dict[str, Any] = {"responseMimeType": "application/json"}
        if schema is not None:
            gen_config["responseSchema"] = schema

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "generationConfig": gen_config,
        }

        timeout_sec = 120.0 if request.images_base64 else 180.0
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            response = await client.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            if response.status_code != 200:
                err = RuntimeError(f"Gemini HTTP {response.status_code}: {response.text[:300]}")
                setattr(err, "status_code", response.status_code)
                raise err
            result_data = response.json()

        try:
            return result_data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError) as key_err:
            raise RuntimeError(f"Gemini response thiếu candidates/parts hợp lệ: {key_err}")

    # ------------------------------------------------------------------
    # BaseAIModel Contract: Single & Batch
    # ------------------------------------------------------------------

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if self._explicit_api_key:
            t0 = time.perf_counter()
            raw_text = await self._call_http(
                api_key=self._explicit_api_key,
                model_name=self.model_name,
                request=request,
            )
            return LLMResponse(
                raw_text=raw_text,
                model_used=self.model_name,
                latency=time.perf_counter() - t0,
                metadata=request.metadata,
            )

        return await run_single_with_fallback(
            model_name=self.model_name,
            request=request,
            call_http=self._call_http,
            key_manager=self.get_key_manager(),
        )

    async def generate_batch(
        self,
        requests: list[LLMRequest],
        mode: ExecutionMode | str = ExecutionMode.ASYNC,
        chapter_label: str = "Chapter",
        on_item_done: Callable[[int, LLMResponse], None] | None = None,
    ) -> list[LLMResponse]:
        mode_val = ExecutionMode(mode) if not isinstance(mode, ExecutionMode) else mode
        km = self.get_key_manager()

        if mode_val == ExecutionMode.RICH:
            return await run_batch_rich(
                model_name=self.model_name,
                requests=requests,
                call_http=self._call_http,
                key_manager=km,
                chapter_label=chapter_label,
                on_item_done=on_item_done,
            )
        elif mode_val == ExecutionMode.SYNC:
            return await run_batch_sync(
                model_name=self.model_name,
                requests=requests,
                call_http=self._call_http,
                key_manager=km,
                chapter_label=chapter_label,
                on_item_done=on_item_done,
            )
        else:
            return await run_batch_async_queue(
                requests=requests,
                call_http=self._call_http,
                key_manager=km,
                chapter_label=chapter_label,
                on_item_done=on_item_done,
            )
