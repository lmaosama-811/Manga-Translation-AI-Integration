"""
Module: app.ai.providers.ollama.fallback
Description: Placeholder cho logic fallback / retry riêng của Local Ollama Model.
             Sau khi test thực tế với model 12B–14B, các chiến lược retry JSON lỗi,
             cold-start timeout, hoặc fallback sang model dự phòng sẽ được bổ sung tại đây.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
