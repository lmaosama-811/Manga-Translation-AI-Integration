"""
Module: app.ai.providers.gemini.key_manager
Description: Quản lý danh sách Google Gemini API Key (Free & Pro),
             round-robin selection, daily RPD exhaustion tracking,
             token-bucket asyncio.Queue pools, và lưu trạng thái JSON.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from enum import Enum

from app.core.config import settings

logger = logging.getLogger(__name__)

# Vietnam Timezone (UTC+7)
VN_TZ = timezone(timedelta(hours=7))


class ErrorType(Enum):
    """Phân loại lỗi Gemini thành 3 nhóm để quyết định hành vi fallback."""
    PER_MODEL       = "per_model"    # Lỗi riêng model → skip model, giữ key
    RATE_LIMIT_RPM  = "rate_limit"   # 429 RPM/TPM → thử model kế / cooldown key
    DAILY_EXHAUSTED = "daily"        # 429 RPD (hết quota ngày) → đánh dấu model trên key


class Key:
    def __init__(self, key: str, key_id: int = 1):
        self.key   = key
        self.id    = key_id
        self.tier  = "free"
        self.current_error = None
        self.reset_day: datetime | None = None
        self.exhausted_models: set[str] = set()
        self.request_count: int = 0

    def calculate_next_reset(self) -> datetime:
        """
        Tính thời gian reset tiếp theo theo giờ Việt Nam (UTC+7):
        - Tháng 4–10 (PDT): 14:00 VN
        - Tháng 11–3 (PST): 15:00 VN
        """
        now_vn = datetime.now(VN_TZ)
        reset_hour = 14 if 4 <= now_vn.month <= 10 else 15
        reset_today = now_vn.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
        return reset_today if now_vn < reset_today else reset_today + timedelta(days=1)


def get_all_api_keys() -> list[Key]:
    """Khởi tạo danh sách Free-tier Key từ `settings.GEMINI_API_KEYS` (bỏ qua chuỗi rỗng)."""
    raw_keys = [k.strip() for k in settings.GEMINI_API_KEYS if k and k.strip()]
    return [Key(api_key, key_id=i + 1) for i, api_key in enumerate(raw_keys)]


class KeyManager:
    """
    Singleton quản lý Gemini API keys + Token-Bucket pools (`free` / `pro`).
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self.keys: list[Key] = get_all_api_keys()
        self._round_robin_index: int = 0
        self._pools: dict[str, asyncio.Queue] = {}

        logger.info(f"🔑 Gemini KeyManager khởi tạo với {len(self.keys)} free API key(s).")
        self.load_state()

    def _mask_key(self, key: Key) -> str:
        if len(key.key) <= 12:
            return key.key[:4] + "..."
        return key.key[:6] + "..." + key.key[-3:]

    # ------------------------------------------------------------------
    # State Persistence (keys_state.json)
    # ------------------------------------------------------------------

    def save_state(self) -> None:
        state_path = "keys_state.json"
        try:
            state_dict = {
                k.key: {
                    "reset_day": k.reset_day.isoformat() if k.reset_day else None,
                    "exhausted_models": list(k.exhausted_models),
                }
                for k in self.keys
            }
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state_dict, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"⚠️ Lỗi khi lưu trạng thái API keys: {e}")

    def load_state(self) -> None:
        state_path = "keys_state.json"
        if not os.path.exists(state_path):
            return
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state_dict = json.load(f)
            for k in self.keys:
                if k.key in state_dict:
                    info = state_dict[k.key]
                    if info.get("reset_day"):
                        k.reset_day = datetime.fromisoformat(info["reset_day"])
                    k.exhausted_models = set(info.get("exhausted_models", []))
        except Exception as e:
            logger.error(f"⚠️ Lỗi khi tải trạng thái API keys: {e}")

    # ------------------------------------------------------------------
    # Quota & Round-Robin Selection
    # ------------------------------------------------------------------

    def get_available_keys_for_models(self, model_names: list[str]) -> list[Key]:
        now_vn = datetime.now(VN_TZ)
        available: list[Key] = []
        state_changed = False

        for k in self.keys:
            if k.reset_day is not None and now_vn >= k.reset_day:
                k.reset_day = None
                k.exhausted_models.clear()
                state_changed = True

            if not model_names:
                if k.reset_day is None:
                    available.append(k)
            elif any(m not in k.exhausted_models for m in model_names):
                available.append(k)

        if state_changed:
            self.save_state()
        return available

    def get_next_key_for_models(self, model_names: list[str]) -> Key:
        available = self.get_available_keys_for_models(model_names)
        if not available:
            exhausted_keys = [k for k in self.keys if any(m in k.exhausted_models for m in model_names)]
            next_reset = min((k.reset_day for k in exhausted_keys if k.reset_day is not None), default=None)
            reset_info = f" đến {next_reset.strftime('%H:%M %d/%m/%Y')} VN" if next_reset else ""
            raise RuntimeError(
                f"🚫 TẤT CẢ GEMINI API KEY ĐÃ HẾT QUOTA CHO CÁC MODEL NÀY. "
                f"Quota sẽ khả dụng trở lại{reset_info}."
            )
        key = available[self._round_robin_index % len(available)]
        self._round_robin_index += 1
        return key

    def mark_model_exhausted(self, key: Key, model_name: str) -> None:
        key.exhausted_models.add(model_name)
        if key.reset_day is None:
            key.reset_day = key.calculate_next_reset()
        logger.warning(
            f"📅 Model {model_name} trên Key {self._mask_key(key)} hết quota ngày (RPD) "
            f"đến {key.reset_day.strftime('%H:%M %d/%m/%Y')} VN."
        )
        self.save_state()

    def reset_daily_tracking(self) -> int:
        for k in self.keys:
            k.reset_day = None
            k.exhausted_models.clear()
        self.save_state()
        return len(self.keys)

    # ------------------------------------------------------------------
    # Token-Bucket Key Pools & Stats
    # ------------------------------------------------------------------

    def get_pool(self, tier: str = "free") -> asyncio.Queue:
        """Lazy-init asyncio.Queue token bucket cho tier 'free' hoặc 'pro'."""
        if tier in self._pools:
            return self._pools[tier]

        pool: asyncio.Queue = asyncio.Queue()

        if tier == "free":
            if not self.keys:
                raise RuntimeError(
                    "Chưa cấu hình GEMINI_API_KEYS trong .env! "
                    "Hãy thêm Gemini API key hoặc chuyển sang dùng Local Model (Ollama)."
                )
            for k in self.keys:
                pool.put_nowait(k)
            logger.info(f"[Gemini:KeyPool:free] ✨ {len(self.keys)} free key(s) ready.")

        elif tier == "pro":
            raw_keys = [k.strip() for k in settings.GEMINI_PRO_API_KEYS if k and k.strip()]
            if not raw_keys:
                raise RuntimeError("Chưa cấu hình GEMINI_PRO_API_KEYS trong .env cho Rich Mode!")
            for i, raw_key in enumerate(raw_keys):
                pool.put_nowait(Key(raw_key, key_id=i + 1))
            logger.info(f"[Gemini:KeyPool:pro] ✨ {len(raw_keys)} pro key(s) ready.")

        else:
            raise ValueError(f"[Gemini:KeyManager] Unknown tier: {tier!r}")

        self._pools[tier] = pool
        return pool

    @staticmethod
    def schedule_return(pool: asyncio.Queue, key: Key, delay: float) -> None:
        """Trả key về pool sau `delay` giây (non-blocking)."""
        async def _return():
            await asyncio.sleep(max(0.0, delay))
            pool.put_nowait(key)
        asyncio.create_task(_return())

    @staticmethod
    def seconds_until_reset(key: Key) -> float:
        reset = key.reset_day if key.reset_day else key.calculate_next_reset()
        delta = (reset - datetime.now(VN_TZ)).total_seconds()
        return max(3600.0, delta)

    def reset_stats(self) -> None:
        for k in self.keys:
            k.request_count = 0

    def log_stats(self, label: str) -> None:
        stats = {
            f"K#{i + 1}[...{k.key[-4:]}]": k.request_count
            for i, k in enumerate(self.keys)
            if k.request_count > 0
        }
        total = sum(stats.values())
        if stats:
            logger.info(f"[{label}] 📊 Gemini Key stats ({total} API calls): {stats}")
        else:
            logger.info(f"[{label}] 📊 Gemini Key stats: no free-pool requests recorded.")
