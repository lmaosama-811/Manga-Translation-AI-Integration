"""
Module: app.ai.providers.gemini.fallback
Description: Cơ chế phân loại lỗi, model-cascade fallback trên 1 key, và các bộ điều phối
             batch (Async Queue / Sync Sequential / Rich Pro Semaphore) riêng cho Google Gemini.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

from app.ai.providers.gemini.key_manager import ErrorType, Key, KeyManager
from app.schemas import LLMRequest, LLMResponse
from app.utils.json_parser import parse_vlm_json

logger = logging.getLogger(__name__)

# Type alias cho hàm gọi HTTP thuần của GeminiModel
HttpCaller = Callable[..., Awaitable[str]]

AVAI_GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
]

GEMINI_REQUESTS_PARALLEL_LIMITS: dict[str, dict] = {
    "gemini-3.1-flash-lite": {"cooldown_seconds": 5},
    "gemini-3.5-flash":      {"cooldown_seconds": 10},
    "gemini-2.5-flash":      {"cooldown_seconds": 10},
}

_DEFAULT_COOLDOWN  = 10.0
_ASYNC_FLASH_MODEL = "gemini-3.1-flash-lite"   # Ép cứng ở mode async để tiết kiệm token
_ASYNC_MAX_RETRIES = 5
_RICH_CONCURRENT   = 30
_RICH_COOLDOWN     = 3.0
_NOVEL_MAX_RETRIES = 3
_NOVEL_RPM_BACKOFF = 5.0


class AllModelsRPMError(Exception):
    """Tất cả model thử trên key hiện tại đều gặp 429 RPM."""


class KeyFullyExhaustedError(Exception):
    """Tất cả model trên key hiện tại đã cạn quota ngày (RPD)."""


def classify_error(error: Exception) -> ErrorType:
    """Phân loại lỗi HTTP/API của Google Gemini thành DAILY_EXHAUSTED, RATE_LIMIT_RPM, hoặc PER_MODEL."""
    error_str = str(error).lower()
    status_code = getattr(error, "status_code", 0)

    if any(kw in error_str for kw in ("daily", "per day", "daily_limit")):
        return ErrorType.DAILY_EXHAUSTED

    if status_code in (429, 503) or any(
        kw in error_str
        for kw in (
            "resource_exhausted", "rate limit", "quota",
            "too many requests", "429", "503", "service unavailable",
        )
    ):
        return ErrorType.RATE_LIMIT_RPM

    return ErrorType.PER_MODEL


def get_model_cooldown(model_name: str) -> float:
    for k, cfg in GEMINI_REQUESTS_PARALLEL_LIMITS.items():
        if model_name.startswith(k) or k.startswith(model_name):
            return float(cfg["cooldown_seconds"])
    return _DEFAULT_COOLDOWN


def build_fallback_cascade(primary_model: str, single_model_only: bool) -> list[str]:
    if single_model_only:
        return [primary_model]
    fallbacks = [m for m in AVAI_GEMINI_MODELS if m.lower() != primary_model.lower()]
    return [primary_model] + fallbacks


# ==================================================================
# Tầng 1: Thử chuỗi model trên 1 API Key duy nhất
# ==================================================================

async def try_models_on_key(
    *,
    key: Key,
    model_names: list[str],
    request: LLMRequest,
    call_http: HttpCaller,
    key_manager: KeyManager,
    validate_manga_json: bool,
) -> tuple[str, str]:
    """Thử lần lượt từng model trong `model_names` trên 1 `Key`. Trả về `(raw_text, model_used)`."""
    try:
        key_label = f"Key#{key_manager.keys.index(key) + 1}"
    except ValueError:
        key_label = f"ProKey[...{key.key[-4:]}]"

    for candidate in model_names:
        if candidate in key.exhausted_models:
            continue

        try:
            logger.debug(f"[Gemini] {key_label}|{candidate} — calling API...")
            key.request_count += 1
            raw_text = await call_http(api_key=key.key, model_name=candidate, request=request)

            if validate_manga_json:
                parsed = parse_vlm_json(raw_text)
                if not isinstance(parsed.get("translations"), list):
                    raise ValueError("VLM response missing valid 'translations' list.")
                if parsed.get("has_dialogue") and not parsed["translations"]:
                    raise ValueError("has_dialogue=true but translations empty.")

            logger.debug(f"[Gemini] ✅ {key_label}|{candidate}")
            return raw_text, candidate

        except Exception as err:
            err_type = classify_error(err)
            if err_type == ErrorType.PER_MODEL:
                logger.warning(f"[Gemini] {key_label}|{candidate} PER_MODEL: {str(err)[:120]} — skip.")
            elif err_type == ErrorType.RATE_LIMIT_RPM:
                logger.warning(f"[Gemini] {key_label}|{candidate} RPM 429 — try next model.")
            elif err_type == ErrorType.DAILY_EXHAUSTED:
                logger.warning(f"[Gemini] {key_label}|{candidate} DAILY_EXHAUSTED — mark & skip.")
                key_manager.mark_model_exhausted(key, candidate)

    if all(m in key.exhausted_models for m in model_names):
        raise KeyFullyExhaustedError(f"{key_label}: all models daily-exhausted.")
    raise AllModelsRPMError(f"{key_label}: all models hit RPM.")


# ==================================================================
# Single-Request Execution (Playground / Novel)
# ==================================================================

async def run_single_with_fallback(
    *,
    model_name: str,
    request: LLMRequest,
    call_http: HttpCaller,
    key_manager: KeyManager,
) -> LLMResponse:
    t0 = time.perf_counter()
    if not key_manager.keys:
        raise RuntimeError(
            "Chưa cấu hình GEMINI_API_KEYS trong .env! "
            "Vui lòng điền Gemini API key hoặc chọn Local Model (Ollama)."
        )

    # Text-only (Novel): chỉ dùng primary model, retry qua tối đa _NOVEL_MAX_RETRIES free keys
    if not request.images_base64:
        free_keys = key_manager.get_available_keys_for_models([model_name]) or key_manager.keys
        last_err: Exception | None = None
        for attempt, key in enumerate(free_keys[:_NOVEL_MAX_RETRIES], start=1):
            try:
                key.request_count += 1
                raw_text = await call_http(api_key=key.key, model_name=model_name, request=request)
                return LLMResponse(
                    raw_text=raw_text,
                    model_used=model_name,
                    latency=time.perf_counter() - t0,
                    metadata=request.metadata,
                )
            except Exception as err:
                last_err = err
                err_type = classify_error(err)
                if err_type == ErrorType.DAILY_EXHAUSTED:
                    key_manager.mark_model_exhausted(key, model_name)
                if err_type == ErrorType.RATE_LIMIT_RPM and attempt < min(_NOVEL_MAX_RETRIES, len(free_keys)):
                    wait = _NOVEL_RPM_BACKOFF * attempt
                    logger.warning(f"[Gemini Novel] RPM key #{attempt} — sleep {wait:.0f}s")
                    await asyncio.sleep(wait)
                else:
                    logger.error(f"[Gemini Novel] Failed key #{attempt}: {err}")
        raise RuntimeError(f"Tất cả Gemini API keys cho Novel đều thất bại: {last_err}")

    # Multimodal (Single-page Manga): Round-robin + full model/key fallback
    model_names = build_fallback_cascade(model_name, single_model_only=False)
    current_key = key_manager.get_next_key_for_models(model_names)
    keys_tried: set[Key] = set()

    while current_key and current_key not in keys_tried:
        keys_tried.add(current_key)
        try:
            raw_text, used_model = await try_models_on_key(
                key=current_key,
                model_names=model_names,
                request=request,
                call_http=call_http,
                key_manager=key_manager,
                validate_manga_json=True,
            )
            return LLMResponse(
                raw_text=raw_text,
                model_used=used_model,
                latency=time.perf_counter() - t0,
                metadata=request.metadata,
            )
        except (AllModelsRPMError, KeyFullyExhaustedError) as key_err:
            logger.warning(f"[Gemini Single] {key_err} — rotating to next key.")
            available = key_manager.get_available_keys_for_models(model_names)
            untried = [k for k in available if k not in keys_tried]
            if untried:
                current_key = untried[0]
            else:
                break

    raise RuntimeError("❌ Tất cả Gemini API keys và models đều đã cạn quota hoặc lỗi.")


# ==================================================================
# Batch Feed Schedulers (Async Queue / Sync Sequential / Rich Pro)
# ==================================================================

async def run_batch_async_queue(
    *,
    requests: list[LLMRequest],
    call_http: HttpCaller,
    key_manager: KeyManager,
    chapter_label: str,
    on_item_done: Callable[[int, LLMResponse], None] | None,
) -> list[LLMResponse]:
    """Work Queue song song trên Free Key Pool; ép cứng `_ASYNC_FLASH_MODEL` để tiết kiệm token."""
    target_model = _ASYNC_FLASH_MODEL
    cooldown = get_model_cooldown(target_model)
    key_pool = key_manager.get_pool("free")
    total = len(requests)

    work_q: asyncio.Queue = asyncio.Queue()
    results_map: dict[int, LLMResponse] = {}
    done_event = asyncio.Event()

    for idx, req in enumerate(requests):
        work_q.put_nowait((idx, req, 0))

    n_workers = 5

    async def _worker() -> None:
        while not done_event.is_set():
            try:
                idx, req, retry_count = await asyncio.wait_for(work_q.get(), timeout=2.0)
            except asyncio.TimeoutError:
                continue

            key = await key_pool.get()
            t0 = time.perf_counter()
            try:
                raw_text, used_model = await try_models_on_key(
                    key=key,
                    model_names=[target_model],
                    request=req,
                    call_http=call_http,
                    key_manager=key_manager,
                    validate_manga_json=bool(req.images_base64),
                )
                resp = LLMResponse(
                    raw_text=raw_text,
                    model_used=used_model,
                    latency=time.perf_counter() - t0,
                    metadata=req.metadata,
                )
                results_map[idx] = resp
                key_manager.schedule_return(key_pool, key, cooldown)
                if on_item_done:
                    on_item_done(idx, resp)

            except AllModelsRPMError:
                extra_cd = round(cooldown * 2.5, 1)
                key_manager.schedule_return(key_pool, key, extra_cd)
                if retry_count < _ASYNC_MAX_RETRIES:
                    logger.warning(
                        f"[{chapter_label}|p{idx}] RPM → re-queue "
                        f"({retry_count + 1}/{_ASYNC_MAX_RETRIES}), cooldown={extra_cd}s"
                    )
                    work_q.put_nowait((idx, req, retry_count + 1))
                else:
                    resp = LLMResponse(
                        model_used=target_model,
                        latency=time.perf_counter() - t0,
                        error="rpm_max_retries",
                        metadata=req.metadata,
                    )
                    results_map[idx] = resp
                    if on_item_done:
                        on_item_done(idx, resp)

            except KeyFullyExhaustedError:
                secs = key_manager.seconds_until_reset(key)
                key_manager.schedule_return(key_pool, key, secs)
                if retry_count < _ASYNC_MAX_RETRIES:
                    logger.warning(
                        f"[{chapter_label}|p{idx}] Key RPD exhausted → delay {secs / 3600:.1f}h, re-queue"
                    )
                    work_q.put_nowait((idx, req, retry_count + 1))
                else:
                    resp = LLMResponse(
                        model_used=target_model,
                        latency=time.perf_counter() - t0,
                        error="rpd_max_retries",
                        metadata=req.metadata,
                    )
                    results_map[idx] = resp
                    if on_item_done:
                        on_item_done(idx, resp)

            except Exception as err:
                key_manager.schedule_return(key_pool, key, cooldown)
                resp = LLMResponse(
                    model_used=target_model,
                    latency=time.perf_counter() - t0,
                    error=str(err),
                    metadata=req.metadata,
                )
                results_map[idx] = resp
                if on_item_done:
                    on_item_done(idx, resp)

            finally:
                work_q.task_done()

    logger.info(
        f"[{chapter_label}] Gemini Async Queue: {n_workers} workers | "
        f"model={target_model!r} | cooldown={cooldown}s | {total} pages"
    )
    worker_tasks = [asyncio.create_task(_worker()) for _ in range(n_workers)]
    await work_q.join()
    done_event.set()
    await asyncio.gather(*worker_tasks, return_exceptions=True)

    return [
        results_map.get(
            i,
            LLMResponse(model_used=target_model, error="worker_missed", metadata=requests[i].metadata),
        )
        for i in range(total)
    ]


async def run_batch_sync(
    *,
    model_name: str,
    requests: list[LLMRequest],
    call_http: HttpCaller,
    key_manager: KeyManager,
    chapter_label: str,
    on_item_done: Callable[[int, LLMResponse], None] | None,
) -> list[LLMResponse]:
    """Tuần tự từng trang qua Free Key Pool với đầy đủ model fallback cascade."""
    pool = key_manager.get_pool("free")
    cooldown = get_model_cooldown(model_name)
    model_names = build_fallback_cascade(model_name, single_model_only=False)
    results: list[LLMResponse] = []

    for idx, req in enumerate(requests):
        key = await pool.get()
        t0 = time.perf_counter()
        try:
            raw_text, used_model = await try_models_on_key(
                key=key,
                model_names=model_names,
                request=req,
                call_http=call_http,
                key_manager=key_manager,
                validate_manga_json=bool(req.images_base64),
            )
            resp = LLMResponse(
                raw_text=raw_text,
                model_used=used_model,
                latency=time.perf_counter() - t0,
                metadata=req.metadata,
            )
        except Exception as err:
            logger.error(f"[{chapter_label}|p{idx}] Sync Gemini failed: {err}")
            resp = LLMResponse(
                model_used=model_name,
                latency=time.perf_counter() - t0,
                error=str(err),
                metadata=req.metadata,
            )
        finally:
            key_manager.schedule_return(pool, key, cooldown)

        results.append(resp)
        if on_item_done:
            on_item_done(idx, resp)

    return results


async def run_batch_rich(
    *,
    model_name: str,
    requests: list[LLMRequest],
    call_http: HttpCaller,
    key_manager: KeyManager,
    chapter_label: str,
    on_item_done: Callable[[int, LLMResponse], None] | None,
) -> list[LLMResponse]:
    """Rich Mode: dùng Pro Key Pool + Semaphore(30) song song tốc độ cao."""
    pro_pool = key_manager.get_pool("pro")
    pro_key = await pro_pool.get()
    sem = asyncio.Semaphore(_RICH_CONCURRENT)

    async def _run_one(idx: int, req: LLMRequest) -> LLMResponse:
        async with sem:
            t0 = time.perf_counter()
            for attempt in range(1, _ASYNC_MAX_RETRIES + 2):
                try:
                    raw_text, used_model = await try_models_on_key(
                        key=pro_key,
                        model_names=[model_name],
                        request=req,
                        call_http=call_http,
                        key_manager=key_manager,
                        validate_manga_json=bool(req.images_base64),
                    )
                    resp = LLMResponse(
                        raw_text=raw_text,
                        model_used=used_model,
                        latency=time.perf_counter() - t0,
                        metadata=req.metadata,
                    )
                    if on_item_done:
                        on_item_done(idx, resp)
                    return resp
                except AllModelsRPMError:
                    wait = _RICH_COOLDOWN * attempt
                    if attempt <= _ASYNC_MAX_RETRIES:
                        logger.warning(
                            f"[{chapter_label}|p{idx}] Pro RPM → sleep {wait:.1f}s "
                            f"({attempt}/{_ASYNC_MAX_RETRIES})"
                        )
                        await asyncio.sleep(wait)
                    else:
                        resp = LLMResponse(
                            model_used=model_name,
                            latency=time.perf_counter() - t0,
                            error="rpm_max_retries",
                            metadata=req.metadata,
                        )
                        if on_item_done:
                            on_item_done(idx, resp)
                        return resp
                except Exception as err:
                    resp = LLMResponse(
                        model_used=model_name,
                        latency=time.perf_counter() - t0,
                        error=str(err),
                        metadata=req.metadata,
                    )
                    if on_item_done:
                        on_item_done(idx, resp)
                    return resp
            return LLMResponse(model_used=model_name, error="exhausted_attempts", metadata=req.metadata)

    try:
        return list(await asyncio.gather(*(_run_one(i, r) for i, r in enumerate(requests))))
    finally:
        pro_pool.put_nowait(pro_key)
