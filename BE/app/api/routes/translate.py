"""
Module: app.api.routes.translate
Description: Slim FastAPI HTTP Router for translation & capability discovery endpoints.
             All pipeline orchestration, concurrency scheduling, and AI provider management
             reside cleanly in `app.pipelines` and `app.ai`.
"""

from __future__ import annotations

import logging
import uuid

# pyrefly: ignore [missing-import]
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
# pyrefly: ignore [missing-import]
from fastapi.responses import JSONResponse

from app.ai.registry import ModelRegistry
from app.pipelines.manga_pipeline import manga_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


# ------------------------------------------------------------------
# Dynamic Capabilities Discovery Endpoint (for Playground & Extension)
# ------------------------------------------------------------------

@router.get("/models")
async def get_available_models() -> JSONResponse:
    """
    Trả về danh sách động các AI Providers, Models (Gemini & Local Ollama),
    Genre Skills và Modes đang được khai báo ở Backend.
    """
    return JSONResponse(content=ModelRegistry.list_capabilities())


# ------------------------------------------------------------------
# Playground Endpoint — Single / Multi-File Upload Translation
# ------------------------------------------------------------------

@router.post("/translate")
async def translate_manga_page(
    files: list[UploadFile] = File(..., description="File(s) ảnh trang truyện (PNG, JPG, JPEG, WEBP)"),
    model: str = Query("gemini-3.5-flash", description="Tên model VLM sử dụng (Gemini hoặc Ollama local)"),
    genre: str = Query("", description="Danh sách skill thể loại, phân tách bằng dấu phẩy"),
    manga_id: str = Query("", description="Slug ID bộ truyện - tự tạo nếu bỏ trống"),
    chapter_number: int = Query(0, description="Số thứ tự chapter"),
    page_index: int = Query(0, description="Số thứ tự trang đầu tiên (tăng dần nếu nhiều trang)"),
) -> JSONResponse:
    manga_id   = manga_id.strip() or str(uuid.uuid4().hex)
    genre_list = [g.strip() for g in genre.split(",") if g.strip()]

    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    for f in files:
        if not (f.filename or "").lower().endswith(valid_exts):
            raise HTTPException(
                status_code=400,
                detail=f"Chỉ hỗ trợ PNG, JPG, JPEG, WEBP. File {f.filename!r} không hợp lệ.",
            )

    try:
        if len(files) == 1:
            file_bytes = await files[0].read()
            result = await manga_pipeline.translate_single_page(
                file_bytes,
                manga_id=manga_id,
                page_index=page_index,
                chapter_number=chapter_number,
                model_name=model,
                genre_list=genre_list,
            )
            return JSONResponse(content={
                "status":           "success",
                "model_used":       result["model_used"],
                "genre_used":       genre_list,
                "has_dialogue":     result["has_dialogue"],
                "time_taken":       result["timings"]["total"],
                "timings":          result["timings"],
                "translations":     result["translations"],
                "translated_image": result["rendered_base64"],
            })

        page_results = []
        for i, f in enumerate(files):
            idx        = page_index + i
            file_bytes = await f.read()
            result     = await manga_pipeline.translate_single_page(
                file_bytes,
                manga_id=manga_id,
                page_index=idx,
                chapter_number=chapter_number,
                model_name=model,
                genre_list=genre_list,
            )
            page_results.append({
                "page_index":       idx,
                "filename":         f.filename or f"page_{idx}",
                "translated_image": result["rendered_base64"],
                "translations":     result["translations"],
                "has_dialogue":     result["has_dialogue"],
                "time_taken":       result["timings"]["total"],
            })
            logger.info(f"[MultiPage] Done page {idx} ({i + 1}/{len(files)})")

        return JSONResponse(content={
            "status":  "success",
            "total":   len(files),
            "results": page_results,
        })

    except Exception as err:
        logger.error(f"Critical error during API execution: {err}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Lỗi hệ thống: {str(err)}")
