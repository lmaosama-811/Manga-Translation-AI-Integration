"""
Package: app.ai
Description: Central AI package — triggers provider registration (Gemini, Ollama, ...)
             and exposes ModelRegistry & factory helpers.
"""

from app.ai.base_model import BaseAIModel, DEFAULT_MANGA_USER_PROMPT
from app.ai.registry import ModelRegistry

# Import concrete providers package so @ModelRegistry.register decorators execute on package load
from app.ai.providers import (
    AVAI_GEMINI_MODELS,
    AVAI_OLLAMA_MODELS,
    GEMINI_REQUESTS_PARALLEL_LIMITS,
    GeminiModel,
    OllamaModel,
)


def get_ai_model(model_name: str) -> BaseAIModel:
    """
    Open-Closed Factory: trả về concrete `BaseAIModel` thông qua `ModelRegistry`.
    """
    return ModelRegistry.create(model_name)


__all__ = [
    "BaseAIModel",
    "DEFAULT_MANGA_USER_PROMPT",
    "ModelRegistry",
    "GeminiModel",
    "OllamaModel",
    "AVAI_GEMINI_MODELS",
    "AVAI_OLLAMA_MODELS",
    "GEMINI_REQUESTS_PARALLEL_LIMITS",
    "get_ai_model",
]
