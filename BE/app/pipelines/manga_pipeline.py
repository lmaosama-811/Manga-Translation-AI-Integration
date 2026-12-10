"""
Module: app.pipelines.manga_pipeline
Description: Unified OOP MangaTranslationPipeline (Template Method + Polymorphic Model Feed).

Một class duy nhất xử lý mọi chế độ (`async`, `sync`, `rich`, single-page) và mọi loại model
(Google Gemini Cloud, Local Ollama VLM 12-14B, hoặc bất kỳ model nào đăng ký vào ModelRegistry):

  Template Flow cho Chapter:
    1. `load_glossary()`      — đọc glossary placeholder từ DB
    2. `prepare_pages()`      — chạy RT-DETR-v2 + vẽ số đỏ Set-of-Mark + đóng gói `list[LLMRequest]`
    3. `run_phase1_vlm()`     — gọi `model.generate_batch(requests, mode=...)` (đa hình theo từng model!)
    4. `save_glossary()`      — lưu glossary placeholder
    5. `run_phase2_render()`  — qua biên giới `PageTranslationArtifact` -> `RenderRegion` -> LaMa + Typeset
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# pyrefly: ignore [missing-import]
from PIL import Image

from app.ai.base_model import DEFAULT_MANGA_USER_PROMPT
from app.pipelines.base import BaseTranslationPipeline
from app.prompts.image_main_prompt import SYSTEM_PROMPT
from app.schemas import ExecutionMode, LLMRequest, LLMResponse, PageTranslationArtifact
from app.services.inpainting import generate_mask, inpaint_image
from app.services.rendering import init_rendering_engine, render_text_bubbles
from app.utils.image import encode_pil_to_base64
from app.utils.json_parser import parse_vlm_json
from app.utils.pipeline_helpers import (
    get_font_path,
    log_timings,
    make_library_path,
    make_library_url,
    prepare_image,
    prepare_text_blocks,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _PreparedMangaPage:
    """Dữ liệu tạm của 1 trang sau bước RT-DETR detection + bubble annotation."""
    page_index:          int
    orig_image:          Image.Image
    vlm_image_base64:    str
    detected_blocks:     list[Any]
    t_image_compression: float


class MangaTranslationPipeline(BaseTranslationPipeline):
    """
    Core Pipeline dịch Manga (tách rời hoàn toàn khỏi FastAPI HTTP Route và Gemini KeyManager).
    """

    # ------------------------------------------------------------------
    # Step A: Image Preparation (RT-DETR + Red Bubble ID Labels) -> LLMRequest
    # ------------------------------------------------------------------

    def _prepare_single_page(
        self,
        image_bytes: bytes,
        *,
        page_index: int,
        system_prompt: str,
    ) -> tuple[_PreparedMangaPage, LLMRequest]:
        t0 = time.perf_counter()
        orig_image, _, vlm_image_base64, detected_blocks = prepare_image(image_bytes)
        t_prep = time.perf_counter() - t0

        prepped = _PreparedMangaPage(
            page_index=page_index,
            orig_image=orig_image,
            vlm_image_base64=vlm_image_base64,
            detected_blocks=detected_blocks,
            t_image_compression=t_prep,
        )
        llm_req = LLMRequest(
            system_prompt=system_prompt,
            user_prompt=DEFAULT_MANGA_USER_PROMPT,
            images_base64=[vlm_image_base64],
            metadata={"page_index": page_index},
        )
        return prepped, llm_req

    @staticmethod
    def _build_artifact(
        prepped: _PreparedMangaPage,
        llm_resp: LLMResponse,
    ) -> PageTranslationArtifact:
        if llm_resp.error:
            return PageTranslationArtifact(
                page_index=prepped.page_index,
                error=llm_resp.error,
            )

        vlm_parsed = parse_vlm_json(llm_resp.raw_text)
        return PageTranslationArtifact(
            page_index=prepped.page_index,
            orig_image=prepped.orig_image,
            vlm_response=vlm_parsed,
            model_used=llm_resp.model_used,
            detected_blocks=prepped.detected_blocks,
            t_image_compression=prepped.t_image_compression,
            t_vlm_api_call=llm_resp.latency,
            error=None,
        )

    # ------------------------------------------------------------------
    # Step B: Phase 2 — Clean Boundary Inpainting & Text Rendering
    # ------------------------------------------------------------------

    async def render_single_page(self, artifact: PageTranslationArtifact) -> dict[str, Any]:
        """
        Phase 2: Nhận `PageTranslationArtifact` chuẩn hóa, chạy LaMa inpainting + text rendering.
        Hoàn toàn độc lập với loại AI Model đã dùng ở Phase 1.
        """
        if artifact.error:
            raise RuntimeError(artifact.error)

        orig_image   = artifact.orig_image
        vlm_response = artifact.vlm_response
        page_index   = artifact.page_index

        has_dialogue = bool(vlm_response.get("has_dialogue", False))
        translations = vlm_response.get("translations", [])

        timings = {
            "image_compression":           artifact.t_image_compression,
            "vlm_api_call":                artifact.t_vlm_api_call,
            "bubble_analysis_typesetting": 0.0,
            "inpainting":                  0.0,
            "rendering":                   0.0,
            "base64_encoding":             0.0,
            "total":                       0.0,
        }

        rendered_image = orig_image

        if has_dialogue and translations:
            t_step = time.perf_counter()
            font_path = get_font_path()
            init_rendering_engine(font_path)
            text_regions, img_rgb = prepare_text_blocks(
                translations,
                orig_image,
                detected_blocks=artifact.detected_blocks,
            )
            timings["bubble_analysis_typesetting"] = time.perf_counter() - t_step

            if text_regions:
                t_inp = time.perf_counter()
                mask = generate_mask(img_rgb, text_regions)
                img_inpainted = await inpaint_image(img_rgb, mask, blk_list=text_regions)
                timings["inpainting"] = time.perf_counter() - t_inp

                t_rend = time.perf_counter()
                img_rendered_arr = await render_text_bubbles(
                    img_inpainted, text_regions, font_path, line_spacing=0.20
                )
                timings["rendering"] = time.perf_counter() - t_rend

                rendered_image = Image.fromarray(img_rendered_arr)
        else:
            logger.debug(f"[p{page_index}] has_dialogue=false — skip render.")

        t_step = time.perf_counter()
        rendered_base64 = encode_pil_to_base64(rendered_image, quality=90)
        timings["base64_encoding"] = time.perf_counter() - t_step

        timings["total"] = (
            timings["image_compression"]
            + timings["vlm_api_call"]
            + timings["bubble_analysis_typesetting"]
            + timings["inpainting"]
            + timings["rendering"]
            + timings["base64_encoding"]
        )
        log_timings(timings, has_dialogue, page_index)

        return {
            "rendered_image":  rendered_image,
            "rendered_base64": rendered_base64,
            "has_dialogue":    has_dialogue,
            "translations":    translations,
            "timings":         timings,
            "model_used":      artifact.model_used,
        }

    async def _run_render_phase(
        self,
        artifacts: list[PageTranslationArtifact],
        out_dir: Path,
        chapter_number: int,
        manga_id: str,
        manga_name: str = "",
        on_page_ready: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Chạy Phase 2 tuần tự cho toàn bộ các trang của chapter."""
        total = len(artifacts)
        logger.info(f"[Ch{chapter_number}] Phase 2/2 start — render {total} pages (sequential)")
        t_phase2 = time.perf_counter()

        saved_paths: list[str] = []
        page_results: list[dict[str, Any]] = []

        for artifact in artifacts:
            page_index = artifact.page_index

            if artifact.error:
                logger.error(
                    f"[Ch{chapter_number}|p{page_index}] VLM error — skip render: {artifact.error}"
                )
                page_results.append({"page_index": page_index, "error": artifact.error})
                continue

            try:
                rendered = await self.render_single_page(artifact)

                filename = f"page_{page_index + 1:03d}.png"
                filepath = out_dir / filename
                rendered["rendered_image"].save(str(filepath), format="PNG")
                saved_paths.append(str(filepath))

                preview_url = make_library_url(manga_name, manga_id, chapter_number, filename)
                page_results.append({
                    "page_index":   page_index,
                    "filename":     filename,
                    "preview_url":  preview_url,
                    "has_dialogue": rendered["has_dialogue"],
                    "time_taken":   rendered["timings"]["total"],
                })
                if on_page_ready:
                    on_page_ready(page_index, preview_url)

            except Exception as render_err:
                logger.error(
                    f"[Ch{chapter_number}|p{page_index}] Render failed: {render_err}",
                    exc_info=True,
                )
                page_results.append({"page_index": page_index, "error": str(render_err)})

        translated_pages = len([r for r in page_results if "error" not in r])
        err_note = f" | ⚠️ {total - translated_pages} lỗi" if translated_pages < total else ""
        logger.info(
            f"[Ch{chapter_number}] Phase 2 done — {time.perf_counter() - t_phase2:.1f}s | "
            f"{translated_pages}/{total} render OK{err_note}"
        )

        return {
            "manga_id":         manga_id,
            "manga_name":       manga_name,
            "chapter_number":   chapter_number,
            "total_pages":      total,
            "translated_pages": translated_pages,
            "saved_paths":      saved_paths,
            "page_results":     page_results,
            "output_dir":       str(out_dir),
        }

    # ------------------------------------------------------------------
    # Public API 1: Single Page Translation (Playground & CLI test_pipeline.py)
    # ------------------------------------------------------------------

    async def translate_single_page(
        self,
        image_bytes: bytes,
        *,
        manga_id: str,
        page_index: int = 0,
        chapter_number: int = 0,
        model_name: str = "gemini-3.5-flash",
        genre_list: list[str] | None = None,
        manga_name: str = "",
    ) -> dict[str, Any]:
        """Dịch 1 trang lẻ: Detect -> VLM (`model.generate`) -> Render."""
        model = self.resolve_model(model_name)
        glossary_terms = await self.load_glossary(manga_id)

        system_prompt = model.build_system_prompt(
            SYSTEM_PROMPT,
            genre=genre_list or [],
            manga_name=manga_name,
            chapter_number=chapter_number,
            glossary_terms=glossary_terms,
        )

        prepped, llm_req = self._prepare_single_page(
            image_bytes,
            page_index=page_index,
            system_prompt=system_prompt,
        )
        llm_resp = await model.generate(llm_req)
        artifact = self._build_artifact(prepped, llm_resp)
        return await self.render_single_page(artifact)

    # ------------------------------------------------------------------
    # Public API 2: Chapter Translation (Template Method cho mọi Mode & Model)
    # ------------------------------------------------------------------

    async def translate_chapter(
        self,
        images_bytes: list[bytes],
        *,
        manga_id: str,
        manga_name: str,
        chapter_number: int,
        mode: ExecutionMode | str = ExecutionMode.ASYNC,
        model_name: str = "gemini-3.1-flash-lite",
        genre_list: list[str] | None = None,
        save_dir: Path | None = None,
        on_page_ready: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        """
        Template Method điều phối dịch toàn bộ chapter cho mọi mode (`async`, `sync`, `rich`)
        và mọi provider (`gemini`, `ollama`, ...).
        """
        from tqdm import tqdm

        mode_val = ExecutionMode(mode) if not isinstance(mode, ExecutionMode) else mode
        genres = genre_list or []
        out_dir = save_dir or make_library_path(manga_name, manga_id, chapter_number)
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(images_bytes)

        model = self.resolve_model(model_name)
        chapter_label = f"{mode_val.value.capitalize()}:{model.provider_name} Ch{chapter_number}"

        model.reset_stats()

        # 1. Load Glossary (placeholder)
        glossary_terms = await self.load_glossary(manga_id)

        system_prompt = model.build_system_prompt(
            SYSTEM_PROMPT,
            genre=genres,
            manga_name=manga_name,
            chapter_number=chapter_number,
            glossary_terms=glossary_terms,
        )

        logger.info(
            f"[{chapter_label}] START — manga={manga_id!r} | {total}p | "
            f"provider={model.provider_name!r} | model={model.model_name!r} | mode={mode_val.value}"
        )

        # 2. Prepare all pages (RT-DETR detection + red bubble_id annotation)
        t_phase1 = time.perf_counter()
        prepped_pages: list[_PreparedMangaPage] = []
        requests: list[LLMRequest] = []

        for idx, img_bytes in enumerate(images_bytes):
            try:
                prepped, req = self._prepare_single_page(
                    img_bytes,
                    page_index=idx,
                    system_prompt=system_prompt,
                )
                prepped_pages.append(prepped)
                requests.append(req)
            except Exception as prep_err:
                logger.error(f"[{chapter_label}|p{idx}] Image prep failed: {prep_err}", exc_info=True)
                # Tạo dummy prepped page đánh dấu lỗi
                prepped_pages.append(
                    _PreparedMangaPage(
                        page_index=idx,
                        orig_image=None,  # type: ignore[arg-type]
                        vlm_image_base64="",
                        detected_blocks=[],
                        t_image_compression=0.0,
                    )
                )
                requests.append(
                    LLMRequest(
                        system_prompt=system_prompt,
                        user_prompt="",
                        images_base64=[],
                        metadata={"page_index": idx, "prep_error": str(prep_err)},
                    )
                )

        # 3. Phase 1: Polymorphic VLM Batch Feed (`model.generate_batch`)
        valid_indices = [i for i, r in enumerate(requests) if "prep_error" not in r.metadata]
        valid_requests = [requests[i] for i in valid_indices]

        pbar = tqdm(total=len(valid_requests), desc=f"[VLM] {chapter_label}", unit="p", ncols=90, leave=True)
        try:
            valid_responses = await model.generate_batch(
                valid_requests,
                mode=mode_val,
                chapter_label=chapter_label,
                on_item_done=lambda _idx, _resp: pbar.update(1),
            )
        finally:
            pbar.close()

        resp_by_page: dict[int, LLMResponse] = {
            valid_indices[pos]: resp for pos, resp in enumerate(valid_responses)
        }

        artifacts: list[PageTranslationArtifact] = []
        for idx in range(total):
            prep_err = requests[idx].metadata.get("prep_error")
            if prep_err:
                artifacts.append(PageTranslationArtifact(page_index=idx, error=f"prep_error: {prep_err}"))
            else:
                artifacts.append(self._build_artifact(prepped_pages[idx], resp_by_page[idx]))

        n_ok = sum(1 for a in artifacts if not a.error)
        logger.info(
            f"[{chapter_label}] Phase 1 done — {time.perf_counter() - t_phase1:.1f}s | {n_ok}/{total} OK"
            + (f" | ⚠️ {total - n_ok} lỗi" if n_ok < total else "")
        )
        model.log_stats(chapter_label)

        # 4. Save Glossary (placeholder)
        await self.save_glossary(
            manga_id,
            [a.to_legacy_dict() for a in artifacts],
            glossary_terms,
        )

        # 5. Phase 2: Sequential Render
        return await self._run_render_phase(
            artifacts,
            out_dir=out_dir,
            chapter_number=chapter_number,
            manga_id=manga_id,
            manga_name=manga_name,
            on_page_ready=on_page_ready,
        )


# Singleton pipeline instance tiện lợi
manga_pipeline = MangaTranslationPipeline()
