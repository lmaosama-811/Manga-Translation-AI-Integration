"""Package: app.ai.providers — Tự động đăng ký toàn bộ AI Model Providers."""

from app.ai.providers.gemini import AVAI_GEMINI_MODELS, GEMINI_REQUESTS_PARALLEL_LIMITS, GeminiModel
from app.ai.providers.ollama import AVAI_OLLAMA_MODELS, OllamaModel

__all__ = [
    "GeminiModel",
    "OllamaModel",
    "AVAI_GEMINI_MODELS",
    "AVAI_OLLAMA_MODELS",
    "GEMINI_REQUESTS_PARALLEL_LIMITS",
]
