from __future__ import annotations

import json
import logging
import time
import traceback
from typing import Any, Dict, Optional

import redis.asyncio as aioredis

from backend_3.registry.base import LLMRegistryBackend
from backend_3.config import REDIS_TTL, REDIS_URL

logger = logging.getLogger(__name__)


class RedisRegistryBackend(LLMRegistryBackend):
    """
    Production-grade Redis-backed registry.
    Safe for multi-worker and multi-server deployments.

    What goes into Redis:
      - full provider metadata for both supervisor + support LLMs (JSON, with TTL)

    What stays in-memory (per process):
      - loaded LLM instances (not serializable — rebuilt from Redis on cache miss)

    Key pattern:
      llm_registry:{thread_id} → JSON string
    """

    _KEY_PREFIX = "llm_registry"

    def __init__(self) -> None:
        try:
            self._redis: aioredis.Redis = aioredis.from_url(
                REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
            )
            self._instance_cache: Dict[str, Dict[str, Any]] = {}
            logger.info("[RedisRegistry] initialized url=%s", REDIS_URL)
        except Exception as e:
            logger.error(
                "[RedisRegistry] init failed: %s\n%s", e, traceback.format_exc()
            )
            raise

    def _key(self, thread_id: str) -> str:
        return f"{self._KEY_PREFIX}:{thread_id}"

    async def set_provider(
        self,
        thread_id:             str,
        user_id:               str,
        supervisor_provider:   str,
        support_provider:      str,
        supervisor_api_key:    Optional[str] = None,
        supervisor_model_name: Optional[str] = None,
        support_api_key:       Optional[str] = None,
        support_model_name:    Optional[str] = None,
    ) -> None:
        try:
            payload = json.dumps({
                "user_id":               user_id,
                "supervisor_provider":   supervisor_provider,
                "supervisor_api_key":    supervisor_api_key,
                "supervisor_model_name": supervisor_model_name,
                "support_provider":      support_provider,
                "support_api_key":       support_api_key,
                "support_model_name":    support_model_name,
                "created_at":            time.time(),
            })
            await self._redis.setex(self._key(thread_id), REDIS_TTL, payload)
            logger.info(
                "[RedisRegistry] set_provider thread=%s "
                "supervisor_provider=%s support_provider=%s "
                "supervisor_api_key_provided=%s support_api_key_provided=%s "
                "supervisor_model_provided=%s support_model_provided=%s ttl=%ds",
                thread_id,
                supervisor_provider, support_provider,
                bool(supervisor_api_key), bool(support_api_key),
                bool(supervisor_model_name), bool(support_model_name),
                REDIS_TTL,
            )
        except Exception as e:
            logger.error(
                "[RedisRegistry] set_provider failed thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def get_provider(self, thread_id: str) -> Optional[Dict[str, Any]]:
        try:
            raw = await self._redis.get(self._key(thread_id))
            if not raw:
                logger.warning("[RedisRegistry] get_provider MISS thread=%s", thread_id)
                return None
            data = json.loads(raw)
            return {
                "user_id":               data["user_id"],
                "supervisor_provider":   data["supervisor_provider"],
                "supervisor_api_key":    data.get("supervisor_api_key"),
                "supervisor_model_name": data.get("supervisor_model_name"),
                "support_provider":      data["support_provider"],
                "support_api_key":       data.get("support_api_key"),
                "support_model_name":    data.get("support_model_name"),
            }
        except json.JSONDecodeError as e:
            logger.error(
                "[RedisRegistry] get_provider JSON parse error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            return None
        except Exception as e:
            logger.error(
                "[RedisRegistry] get_provider error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def set_llm_instances(
        self,
        thread_id: str,
        instances: Dict[str, Any],
    ) -> None:
        try:
            self._instance_cache[thread_id] = instances
            logger.info(
                "[RedisRegistry] set_llm_instances (in-memory) thread=%s keys=%s",
                thread_id, list(instances.keys()),
            )
        except Exception as e:
            logger.error(
                "[RedisRegistry] set_llm_instances error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def get_llm_instances(self, thread_id: str) -> Optional[Dict[str, Any]]:
        try:
            instances = self._instance_cache.get(thread_id)
            if not instances:
                logger.warning(
                    "[RedisRegistry] get_llm_instances MISS (cache) thread=%s", thread_id
                )
                return None
            return instances
        except Exception as e:
            logger.error(
                "[RedisRegistry] get_llm_instances error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def exists(self, thread_id: str) -> bool:
        try:
            result = await self._redis.exists(self._key(thread_id))
            return bool(result)
        except Exception as e:
            logger.error(
                "[RedisRegistry] exists error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def delete(self, thread_id: str) -> None:
        try:
            await self._redis.delete(self._key(thread_id))
            self._instance_cache.pop(thread_id, None)
            logger.info("[RedisRegistry] deleted thread=%s", thread_id)
        except Exception as e:
            logger.error(
                "[RedisRegistry] delete error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def close(self) -> None:
        try:
            await self._redis.aclose()
            logger.info("[RedisRegistry] connection closed")
        except Exception as e:
            logger.error("[RedisRegistry] close error: %s\n%s", e, traceback.format_exc())