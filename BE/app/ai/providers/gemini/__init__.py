"""Package: app.ai.providers.gemini"""

from app.ai.providers.gemini.fallback import (
    AVAI_GEMINI_MODELS,
    AllModelsRPMError,
    GEMINI_REQUESTS_PARALLEL_LIMITS,
    KeyFullyExhaustedError,
    classify_error,
)
from app.ai.providers.gemini.key_manager import ErrorType, Key, KeyManager
from app.ai.providers.gemini.model import GEMINI_RESPONSE_SCHEMA, GeminiModel

__all__ = [
    "GeminiModel",
    "KeyManager",
    "Key",
    "ErrorType",
    "AVAI_GEMINI_MODELS",
    "GEMINI_REQUESTS_PARALLEL_LIMITS",
    "GEMINI_RESPONSE_SCHEMA",
    "AllModelsRPMError",
    "KeyFullyExhaustedError",
    "classify_error",
]
