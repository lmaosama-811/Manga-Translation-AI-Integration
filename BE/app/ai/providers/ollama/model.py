"""
Module: app.ai.providers.ollama.model
Description: Local / Self-hosted Ollama VLM & LLM subclass of BaseAIModel.
             Hoàn toàn độc lập với Gemini / KeyManager; hỗ trợ cả Manga (ảnh) và Novel (text),
             chạy tuần tự (`sync`) hoặc song song có kiểm soát VRAM bằng GPU Semaphore (`async`/`rich`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

import httpx

from app.ai.base_model import BaseAIModel
from app.ai.registry import ModelRegistry
from app.core.config import settings
from app.schemas import ExecutionMode, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

# Danh sách model Ollama khai báo ở BE (FE Playground & Extension tự động đồng bộ theo danh sách này)
AVAI_OLLAMA_MODELS: list[str] = [
    "gemma3:12b",
    "qwen2.5vl:7b",
    "minicpm-v:8b",
]


@ModelRegistry.register("ollama", prefixes=("ollama:",), is_default=True)
class OllamaModel(BaseAIModel):
    """Local / Self-hosted Ollama AI Provider."""

    provider_name: str = "ollama"
    provider_label: str = "Ollama (Local GPU)"

    _gpu_semaphore: asyncio.Semaphore | None = None
    _sem_limit: int = 0

    def __init__(self, model_name: str):
        super().__init__(model_name)
        self._total_requests: int = 0
        self._total_latency: float = 0.0

    @classmethod
    def _get_semaphore(cls) -> asyncio.Semaphore:
        limit = max(1, int(getattr(settings, "OLLAMA_MAX_CONCURRENCY", 2)))
        if cls._gpu_semaphore is None or cls._sem_limit != limit:
            cls._gpu_semaphore = asyncio.Semaphore(limit)
            cls._sem_limit = limit
        return cls._gpu_semaphore

    @classmethod
    def list_models(cls) -> list[dict[str, str]]:
        return [{"value": m, "label": f"{m} (Local)"} for m in AVAI_OLLAMA_MODELS]

    def reset_stats(self) -> None:
        self._total_requests = 0
        self._total_latency = 0.0

    def log_stats(self, label: str) -> None:
        if self._total_requests > 0:
            avg = self._total_latency / self._total_requests
            logger.info(
                f"[{label}] 🖥️ Ollama Local stats ({self.model_name}): "
                f"{self._total_requests} calls | avg={avg:.1f}s/req"
            )

    # ------------------------------------------------------------------
    # Single Request Execution
    # ------------------------------------------------------------------

    async def generate(self, request: LLMRequest) -> LLMResponse:
        ollama_url = settings.OLLAMA_API_URL
        t0 = time.perf_counter()

        user_msg: dict[str, Any] = {
            "role": "user",
            "content": request.user_prompt,
        }
        if request.images_base64:
            user_msg["images"] = list(request.images_base64)

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                user_msg,
            ],
            "stream": False,
            "format": "json",
        }

        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                response = await client.post(
                    ollama_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
        except httpx.ConnectError as conn_err:
            raise RuntimeError(
                f"Không kết nối được tới Ollama server tại {ollama_url}. "
                f"Hãy chắc chắn bạn đã bật `ollama serve`! ({conn_err})"
            ) from conn_err

        if response.status_code != 200:
            raise RuntimeError(
                f"Lỗi từ Ollama ({response.status_code}) với model {self.model_name!r}: {response.text[:300]}"
            )

        result_data = response.json()
        raw_text = result_data.get("message", {}).get("content", "").strip()
        elapsed = time.perf_counter() - t0

        self._total_requests += 1
        self._total_latency += elapsed

        return LLMResponse(
            raw_text=raw_text,
            model_used=self.model_name,
            latency=elapsed,
            metadata=request.metadata,
        )

    # ------------------------------------------------------------------
    # Batch Feed (Sequential vs Parallel GPU Semaphore)
    # ------------------------------------------------------------------

    async def generate_batch(
        self,
        requests: list[LLMRequest],
        mode: ExecutionMode | str = ExecutionMode.ASYNC,
        chapter_label: str = "LocalBatch",
        on_item_done: Callable[[int, LLMResponse], None] | None = None,
    ) -> list[LLMResponse]:
        mode_val = ExecutionMode(mode) if not isinstance(mode, ExecutionMode) else mode

        if mode_val == ExecutionMode.SYNC:
            logger.info(
                f"[{chapter_label}] 🖥️ Ollama Sequential feed | model={self.model_name!r} | {len(requests)} pages"
            )
            return await super().generate_batch(
                requests,
                mode=mode_val,
                chapter_label=chapter_label,
                on_item_done=on_item_done,
            )

        sem = self._get_semaphore()
        logger.info(
            f"[{chapter_label}] 🖥️ Ollama Parallel feed | model={self.model_name!r} | "
            f"max_concurrency={self._sem_limit} | {len(requests)} pages"
        )

        async def _run_one(idx: int, req: LLMRequest) -> LLMResponse:
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await self.generate(req)
                except Exception as err:
                    logger.error(f"[{chapter_label}|p{idx}] Ollama error: {err}")
                    resp = LLMResponse(
                        raw_text="",
                        model_used=self.model_name,
                        latency=time.perf_counter() - t0,
                        error=str(err),
                        metadata=req.metadata,
                    )
                if on_item_done is not None:
                    on_item_done(idx, resp)
                return resp

        return list(await asyncio.gather(*(_run_one(i, r) for i, r in enumerate(requests))))
