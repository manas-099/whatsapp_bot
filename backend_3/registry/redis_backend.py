from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import redis.asyncio as aioredis

from backend_3.registry.base import LLMRegistryBackend
from config import REDIS_TTL, REDIS_URL

logger = logging.getLogger(__name__)


class RedisRegistryBackend(LLMRegistryBackend):
    """
    Production-grade Redis-backed registry.
    Safe for multi-worker and multi-server deployments.

    What goes into Redis:
      - provider name + user_id + created_at  (JSON string, with TTL)

    What stays in-memory (per process):
      - loaded LLM instances  (not serializable — rebuilt from Redis on cache miss)

    Key pattern:
      llm_registry:{thread_id}  →  JSON string
    """

    _KEY_PREFIX = "llm_registry"

    def __init__(self) -> None:
        self._redis: aioredis.Redis = aioredis.from_url(
            REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
        )
        # In-process cache for LLM instances — not in Redis
        self._instance_cache: Dict[str, Dict[str, Any]] = {}
        logger.info("[RedisRegistry] initialized url=%s", REDIS_URL)

    def _key(self, thread_id: str) -> str:
        return f"{self._KEY_PREFIX}:{thread_id}"

    async def set_provider(
        self,
        thread_id: str,
        provider:  str,
        user_id:   str,
    ) -> None:
        import time
        payload = json.dumps({
            "provider":   provider,
            "user_id":    user_id,
            "created_at": time.time(),
        })
        await self._redis.setex(self._key(thread_id), REDIS_TTL, payload)
        logger.info(
            "[RedisRegistry] set_provider thread=%s provider=%s user=%s ttl=%ds",
            thread_id, provider, user_id, REDIS_TTL,
        )

    async def get_provider(self, thread_id: str) -> Optional[Dict[str, str]]:
        raw = await self._redis.get(self._key(thread_id))
        if not raw:
            logger.warning("[RedisRegistry] get_provider MISS thread=%s", thread_id)
            return None
        data = json.loads(raw)
        return {"provider": data["provider"], "user_id": data["user_id"]}

    async def set_llm_instances(
        self,
        thread_id: str,
        instances: Dict[str, Any],
    ) -> None:
        # Always in-process memory — Redis cannot store Python objects
        self._instance_cache[thread_id] = instances
        logger.info(
            "[RedisRegistry] set_llm_instances (in-memory cache) thread=%s keys=%s",
            thread_id, list(instances.keys()),
        )

    async def get_llm_instances(self, thread_id: str) -> Optional[Dict[str, Any]]:
        instances = self._instance_cache.get(thread_id)
        if not instances:
            logger.warning(
                "[RedisRegistry] get_llm_instances MISS (cache) thread=%s — will reload from provider",
                thread_id,
            )
            return None
        return instances

    async def exists(self, thread_id: str) -> bool:
        result = await self._redis.exists(self._key(thread_id))
        return bool(result)

    async def delete(self, thread_id: str) -> None:
        await self._redis.delete(self._key(thread_id))
        self._instance_cache.pop(thread_id, None)
        logger.info("[RedisRegistry] deleted thread=%s", thread_id)

    async def close(self) -> None:
        """Call on app shutdown."""
        await self._redis.aclose()
        logger.info("[RedisRegistry] connection closed")