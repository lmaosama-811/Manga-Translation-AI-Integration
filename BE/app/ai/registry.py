"""
Module: app.ai.registry
Description: Open-Closed Registry cho các AI Model Providers.

Để tích hợp thêm một provider mới (ví dụ vLLM, LM Studio, Anthropic, Local PyTorch...):
  1. Kế thừa `BaseAIModel`.
  2. Đăng ký class bằng `@ModelRegistry.register("vllm", prefix_match=("vllm:",))`
  => Không cần sửa code pipeline hay if/else ở bất kỳ đâu!
"""

from __future__ import annotations

import logging
from typing import Type

from app.ai.base_model import BaseAIModel

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Central Registry ánh xạ tên model hoặc prefix `provider:model_name` sang `BaseAIModel` subclass.
    """

    _providers: dict[str, Type[BaseAIModel]] = {}
    _prefixes: list[tuple[str, str]] = []          # [(prefix_lower, provider_key)]
    _default_provider: str = "ollama"              # Nếu không khớp prefix riêng -> route về local Ollama

    @classmethod
    def register(
        cls,
        provider_key: str,
        *,
        prefixes: tuple[str, ...] = (),
        is_default: bool = False,
    ):
        """
        Decorator đăng ký một `BaseAIModel` subclass vào hệ thống.

        Ví dụ:
            @ModelRegistry.register("gemini", prefixes=("gemini",))
            class GeminiModel(BaseAIModel): ...
        """
        key = provider_key.strip().lower()

        def _decorator(model_cls: Type[BaseAIModel]) -> Type[BaseAIModel]:
            cls._providers[key] = model_cls
            for p in prefixes:
                p_clean = p.strip().lower()
                if (p_clean, key) not in cls._prefixes:
                    cls._prefixes.append((p_clean, key))
            if is_default:
                cls._default_provider = key
            logger.debug(f"[ModelRegistry] Registered provider '{key}' -> {model_cls.__name__}")
            return model_cls

        return _decorator

    @classmethod
    def resolve_provider_and_model(cls, model_spec: str) -> tuple[Type[BaseAIModel], str, str]:
        """
        Phân giải chuỗi `model_spec` thành `(ModelClass, clean_model_name, provider_key)`.

        Hỗ trợ 2 cú pháp:
          1. Tường minh: `"ollama:qwen2.5vl:14b"` hoặc `"gemini:gemini-3.5-flash"`
          2. Ngầm định (backward-compat):
             - Khớp danh sách model đã khai báo trong `ModelClass.list_models()`
             - Hoặc khớp theo `prefixes` (vd `"gemini-*"` -> `"gemini"`)
             - Mặc định fallback sang `_default_provider` (`"ollama"`).
        """
        raw = (model_spec or "").strip()
        if not raw:
            raw = "gemini-3.1-flash-lite"

        # 1. Cú pháp tường minh `provider:model_name` (lưu ý Ollama dùng `model:tag` nên chỉ tách nếu phần đầu là tên provider đã đăng ký)
        if ":" in raw:
            maybe_provider, remainder = raw.split(":", 1)
            p_key = maybe_provider.strip().lower()
            if p_key in cls._providers and remainder.strip():
                return cls._providers[p_key], remainder.strip(), p_key

        raw_lower = raw.lower()

        # 2. Khớp chính xác theo danh sách model khai báo của từng provider
        for p_key, model_cls in cls._providers.items():
            declared_values = {m["value"].lower() for m in model_cls.list_models()}
            if raw_lower in declared_values:
                return model_cls, raw, p_key

        # 3. Khớp theo prefix (ví dụ "gemini" -> GeminiModel)
        for prefix, p_key in cls._prefixes:
            if raw_lower.startswith(prefix) and p_key in cls._providers:
                return cls._providers[p_key], raw, p_key

        # 4. Mặc định route về default provider (Ollama cho mọi tên model local tự do như `gemma3:12b`, `qwen2.5vl:7b`)
        default_cls = cls._providers.get(cls._default_provider)
        if default_cls is None:
            raise RuntimeError(f"[ModelRegistry] Không tìm thấy provider phù hợp cho model {model_spec!r}.")
        return default_cls, raw, cls._default_provider

    @classmethod
    def create(cls, model_spec: str) -> BaseAIModel:
        """Khởi tạo instance `BaseAIModel` từ `model_spec`."""
        model_cls, clean_name, _ = cls.resolve_provider_and_model(model_spec)
        return model_cls(clean_name)

    @classmethod
    def get_provider_class(cls, provider_key: str) -> Type[BaseAIModel] | None:
        return cls._providers.get(provider_key.strip().lower())

    @classmethod
    def list_capabilities(cls) -> dict:
        """
        Tổng hợp toàn bộ providers, models, modes và genre skills hiện có ở Backend
        để Frontend (Playground & Chrome Extension) tự động render động.
        """
        from app.prompts.SKILLS import SKILLS

        providers_payload: dict[str, dict] = {}
        flat_models: list[dict] = []

        for p_key, model_cls in cls._providers.items():
            models = model_cls.list_models()
            providers_payload[p_key] = {
                "key":    p_key,
                "label":  getattr(model_cls, "provider_label", p_key.upper()),
                "models": models,
            }
            for m in models:
                flat_models.append({
                    **m,
                    "provider": p_key,
                    "provider_label": getattr(model_cls, "provider_label", p_key.upper()),
                })

        skill_labels = {
            "action":     "⚔️ Action / Isekai",
            "comedy":     "😄 Comedy",
            "historical": "📜 Historical",
            "mysterious": "👁️ Mystery / Horror",
        }
        skills_list = [
            {"key": k, "label": skill_labels.get(k, k.replace("_", " ").title())}
            for k in SKILLS.keys()
        ]

        return {
            "providers": providers_payload,
            "models":    flat_models,
            "skills":    skills_list,
            "modes":     ["async", "sync", "rich", "novel"],
        }
