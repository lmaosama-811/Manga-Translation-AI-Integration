"""
Module: app.utils.pipeline_helpers
Description: Pure image & typesetting helper functions for the translation pipeline:
             - Font path discovery
             - Library output path / URL builders
             - RT-DETR-v2 bubble detection & red-label annotation (prepare_image)
             - Text block mapping into clean RenderRegion objects for Phase 2 (prepare_text_blocks)
             - Per-page timing logger

Note:
  Toàn bộ logic quản lý API Key Pool và VLM fallback đã được đóng gói hoàn toàn
  vào tầng `app.ai` (cụ thể bên trong `GeminiModel`), giúp module này hoàn toàn
  độc lập với nhà cung cấp AI (Cloud hay Local).
"""

import re
import os
import logging
import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
# pyrefly: ignore [missing-import]
from PIL import Image

from app.core.config import settings
from app.schemas import RenderRegion
from app.utils.image import read_image_to_pil, compress_and_encode_image, encode_pil_to_base64

logger = logging.getLogger(__name__)


# ===========================================================================
# Library path utilities
# CWD = BE/ sau khi run.py thực hiện chdir
# ===========================================================================

_LIBRARY_DIR = Path("../library")


def make_library_path(manga_name: str, manga_id: str, chapter_number: int) -> Path:
    """
    Compute đường dẫn output cho 1 chapter dịch trong library/.
    Cấu trúc: library/{manga_name} [{manga_id[:8]}]/{chapter_number}/
    """
    safe_name = re.sub(r'[\\/:*?"<>|]', "_", manga_name).strip() or "Unknown"
    folder    = f"{safe_name} [{manga_id[:8]}]"
    return _LIBRARY_DIR / folder / str(chapter_number)


def make_library_url(manga_name: str, manga_id: str, chapter_number: int, filename: str) -> str:
    """Compute URL /library/... cho browser load ảnh từ server."""
    safe_name = re.sub(r'[\\/:*?"<>|]', "_", manga_name).strip() or "Unknown"
    folder    = f"{safe_name} [{manga_id[:8]}]"
    return f"/library/{folder}/{chapter_number}/{filename}"


# ===========================================================================
# Bubble annotation helper (Compact labels on tight text bbox xyxy)
# ===========================================================================

def annotate_bubbles_with_numbers(
    img_rgb: np.ndarray,
    text_blocks: list,
) -> np.ndarray:
    """
    Vẽ nhãn số màu đỏ đậm (1, 2, 3...) tại góc trên-trái của từng TEXT BBOX (xyxy).
    Nền hình chữ nhật trắng nhỏ giúp số nổi bật trên mọi loại nền.
    """
    annotated  = img_rgb.copy()
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 2

    for blk in text_blocks:
        if getattr(blk, "xyxy", None) is None:
            continue
        x1, y1, _, _ = blk.xyxy
        bubble_id = getattr(blk, "bubble_id", None)
        if bubble_id is None:
            continue

        label = str(bubble_id)
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

        badge_w = text_w + 6
        badge_h = text_h + 6

        bg_x1 = max(0, int(x1))
        bg_x2 = min(annotated.shape[1], bg_x1 + badge_w)

        if int(y1) - badge_h >= 0:
            bg_y2 = int(y1) - 2
            bg_y1 = bg_y2 - badge_h
        else:
            bg_y1 = max(0, int(y1))
            bg_y2 = bg_y1 + badge_h

        cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), (255, 255, 255), -1)
        cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), (210, 0, 0), 1)

        cv2.putText(
            annotated, label,
            (bg_x1 + 3, bg_y2 - 3),
            font, font_scale, (210, 0, 0), thickness, cv2.LINE_AA,
        )

    return annotated


# ===========================================================================
# Image preparation (RT-DETR-v2 + Set-of-Mark red bubble_id annotation)
# ===========================================================================

def prepare_image(
    file_bytes: bytes,
) -> tuple[Image.Image, str, str, list]:
    """
    Đọc ảnh, chạy RT-DETR-v2 PyTorch FP32 detector, vẽ bubble_id trên vùng chữ (xyxy) và trả về.

    Returns:
        (orig_image, image_base64, vlm_image_base64, detected_text_blocks)
    """
    orig_image = read_image_to_pil(file_bytes)
    img_rgb    = np.array(orig_image.convert("RGB"))

    # ── Bước 1: Chạy RT-DETR-v2 PyTorch FP32 detector ───────────────────────
    detected_text_blocks: list = []
    try:
        from app.detection.rt_detr import get_detector
        detector = get_detector()
        detected_text_blocks = detector.detect(img_rgb)
        logger.info(f"[Detector FP32] Phát hiện {len(detected_text_blocks)} khối chữ (TextBlock).")
    except Exception as det_err:
        logger.error(f"[Detector FP32] Detection thất bại: {det_err}", exc_info=True)

    # ── Bước 2: Nén ảnh gốc → preview base64 ─────────────────────────────────
    try:
        image_base64 = compress_and_encode_image(
            orig_image,
            max_size=settings.MAX_IMAGE_SIZE,
            quality=80,
        )
    except Exception as img_err:
        logger.warning(f"Image compression failed, falling back to raw encode: {img_err}")
        image_base64 = base64.b64encode(file_bytes).decode("utf-8")

    # ── Bước 3: Vẽ bubble_id trên vùng chữ (xyxy) → vlm base64 ──────────────
    try:
        if detected_text_blocks:
            annotated_rgb = annotate_bubbles_with_numbers(img_rgb, detected_text_blocks)
        else:
            annotated_rgb = img_rgb

        annotated_pil    = Image.fromarray(annotated_rgb)
        vlm_image_base64 = encode_pil_to_base64(annotated_pil, quality=85)
        logger.debug("Bubble ID annotation applied to VLM image.")
    except Exception as ann_err:
        logger.warning(f"Bubble annotation failed (non-fatal): {ann_err}")
        vlm_image_base64 = image_base64

    return orig_image, image_base64, vlm_image_base64, detected_text_blocks


# ===========================================================================
# Timing & Error helpers
# ===========================================================================

def log_timings(timings: dict, has_dialogue: bool, page_index: int) -> None:
    """Chi tiết thời gian từng bước — DEBUG only."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    parts = [
        f"img={timings['image_compression']:.2f}s",
        f"vlm={timings['vlm_api_call']:.2f}s",
    ]
    if has_dialogue:
        parts += [
            f"typeset={timings['bubble_analysis_typesetting']:.2f}s",
            f"inpaint={timings['inpainting']:.2f}s",
            f"render={timings['rendering']:.2f}s",
        ]
    parts.append(f"total={timings['total']:.2f}s")
    logger.debug(f"[Page {page_index}] timings: {' | '.join(parts)}")


def make_vlm_error(page_index: int, reason: str = "unknown") -> dict:
    """Tạo VLM error result chuẩn cho trang không dịch được."""
    return {"page_index": page_index, "error": reason}


# ===========================================================================
# Font path discovery
# ===========================================================================

def get_font_path() -> str:
    """Selects the first valid font path from configuration settings."""
    font_path = settings.DEFAULT_FONT_PATH
    if not os.path.exists(font_path):
        for f in settings.FALLBACK_FONTS:
            if os.path.exists(f):
                font_path = f
                break
    return font_path


# ===========================================================================
# Text block pre-processing (Anti-Corruption Layer -> Phase 2 RenderRegion)
# ===========================================================================

def prepare_text_blocks(
    translations: list[dict[str, Any]],
    orig_image: Image.Image,
    detected_blocks: list | None = None,
) -> tuple[list[RenderRegion], np.ndarray]:
    """
    Ánh xạ kết quả dịch từ VLM (Cloud hoặc Local) sang danh sách `RenderRegion`
    chuẩn hóa cho Phase 2 (Inpainting + Text Rendering).

    Sử dụng Dual-Box từ RT-DETR-v2 FP32 Detector:
      - `matched_block.xyxy`: Tọa độ vùng chữ thắt chặt (dùng cho Typesetting & Render).
      - `matched_block.bubble_xyxy`: Tọa độ bong bóng thoại bao ngoài (dùng cho Inpainting).
      - `matched_block.direction`: Hướng chữ ('horizontal' | 'vertical').
    """
    from app.detection.rt_detr import extract_foreground_color as rt_extract_fg

    text_regions: list[RenderRegion] = []
    W_orig, H_orig = orig_image.size
    img_rgb = np.array(orig_image.convert("RGB"))

    blocks_map: dict[int, Any] = {}
    if detected_blocks:
        for idx, blk in enumerate(detected_blocks, start=1):
            bid = getattr(blk, "bubble_id", idx)
            blocks_map[bid] = blk

    for box_item in translations:
        if not isinstance(box_item, dict):
            continue

        vietnamese_text = box_item.get("text_vi", "")
        if not isinstance(vietnamese_text, str) or not vietnamese_text.strip():
            continue
        vietnamese_text = vietnamese_text.strip()

        matched_blk = None
        bubble_id = box_item.get("bubble_id")
        if bubble_id is not None:
            try:
                matched_blk = blocks_map.get(int(bubble_id))
            except (ValueError, TypeError):
                pass

        has_outer_bubble = False
        if matched_blk is not None and getattr(matched_blk, "xyxy", None) is not None:
            x1, y1, x2, y2 = [int(v) for v in matched_blk.xyxy]
            if getattr(matched_blk, "bubble_xyxy", None) is not None:
                ix1, iy1, ix2, iy2 = [int(v) for v in matched_blk.bubble_xyxy]
                has_outer_bubble = True
            else:
                ix1, iy1, ix2, iy2 = x1, y1, x2, y2
        else:
            # Fallback: box_2d 0-1000 scale nếu VLM tự trả tọa độ
            box_2d = box_item.get("box_2d")
            if not box_2d or not isinstance(box_2d, list) or len(box_2d) != 4:
                continue
            try:
                ymin = max(0, min(1000, int(box_2d[0])))
                xmin = max(0, min(1000, int(box_2d[1])))
                ymax = max(0, min(1000, int(box_2d[2])))
                xmax = max(0, min(1000, int(box_2d[3])))
            except (ValueError, TypeError):
                continue

            x1 = int(xmin * W_orig / 1000)
            y1 = int(ymin * H_orig / 1000)
            x2 = int(xmax * W_orig / 1000)
            y2 = int(ymax * H_orig / 1000)
            ix1, iy1, ix2, iy2 = x1, y1, x2, y2

        # Clamp tọa độ trong khổ ảnh gốc
        x1, x2   = max(0, min(W_orig, x1)), max(0, min(W_orig, x2))
        y1, y2   = max(0, min(H_orig, y1)), max(0, min(H_orig, y2))
        ix1, ix2 = max(0, min(W_orig, ix1)), max(0, min(W_orig, ix2))
        iy1, iy2 = max(0, min(H_orig, iy1)), max(0, min(H_orig, iy2))

        if x2 - x1 < 5 or y2 - y1 < 5:
            continue

        box_height = y2 - y1

        # ── Ước lượng màu chữ (Border-Otsu từ rt_detr, giống 100% comic-translate) ──
        crop_rgb_for_color = img_rgb[y1:y2, x1:x2]
        fg_extracted = rt_extract_fg(crop_rgb_for_color)
        if fg_extracted is not None:
            fg_color = (int(fg_extracted[0]), int(fg_extracted[1]), int(fg_extracted[2]))
        else:
            bg_brightness = float(np.mean(crop_rgb_for_color)) if crop_rgb_for_color.size > 0 else 255.0
            fg_color = (0, 0, 0) if bg_brightness > 127 else (255, 255, 255)

        text_cls      = getattr(matched_blk, "text_class", "text_bubble") if matched_blk else "text_bubble"
        alignment_val = "center" if text_cls == "text_bubble" else "left"

        region_xyxy        = np.array([x1, y1, x2, y2], dtype=np.int32)
        region_bubble_xyxy = np.array([ix1, iy1, ix2, iy2], dtype=np.int32) if has_outer_bubble else None

        bub_h    = int(region_bubble_xyxy[3] - region_bubble_xyxy[1]) if region_bubble_xyxy is not None else box_height
        max_font = max(18, min(int(bub_h / 2.5), 52))
        min_font = 10

        rr = RenderRegion(
            xyxy=region_xyxy,
            bubble_xyxy=region_bubble_xyxy,
            text_class=text_cls,
            translation=vietnamese_text,
            alignment=alignment_val,
            font_color=fg_color,
            min_font_size=min_font,
            max_font_size=max_font,
            source_lang_direction=getattr(matched_blk, "direction", "horizontal") if matched_blk else "horizontal",
        )
        text_regions.append(rr)

    logger.info(f"prepare_text_blocks: {len(text_regions)} RenderRegion(s) prepared for Phase 2.")
    return text_regions, img_rgb
