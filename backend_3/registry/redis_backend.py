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
      - full provider metadata for both supervisor + support LLMs +
        lender_id + WhatsApp creds (JSON, with TTL)
      - (lender_id, phone_number) → thread_id mapping (with TTL)
      - whatsapp_phone_number_id → lender_id mapping (no TTL — stable config)

    What stays in-memory (per process):
      - loaded LLM instances (not serializable — rebuilt from Redis on cache miss)

    Key patterns:
      llm_registry:{thread_id}                  → JSON string
      phone_map:{lender_id}:{phone_number}      → thread_id string
      lender_phone_number_id:{phone_number_id}  → lender_id string (no TTL)
    """

    _KEY_PREFIX              = "llm_registry"
    _PHONE_KEY_PREFIX        = "phone_map"
    _LENDER_PHONE_KEY_PREFIX = "lender_phone_number_id"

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

    def _phone_key(self, lender_id: str, phone_number: str) -> str:
        return f"{self._PHONE_KEY_PREFIX}:{lender_id}:{phone_number}"

    def _lender_phone_number_key(self, whatsapp_phone_number_id: str) -> str:
        return f"{self._LENDER_PHONE_KEY_PREFIX}:{whatsapp_phone_number_id}"

    async def set_provider(
        self,
        thread_id:                str,
        user_id:                  str,
        lender_id:                str,
        supervisor_provider:      str,
        support_provider:         str,
        supervisor_api_key:       Optional[str] = None,
        supervisor_model_name:    Optional[str] = None,
        support_api_key:          Optional[str] = None,
        support_model_name:       Optional[str] = None,
        whatsapp_phone_number_id: Optional[str] = None,
        whatsapp_access_token:    Optional[str] = None,
        whatsapp_verify_token:    Optional[str] = None,
    ) -> None:
        try:
            payload = json.dumps({
                "user_id":                  user_id,
                "lender_id":                lender_id,
                "supervisor_provider":      supervisor_provider,
                "supervisor_api_key":       supervisor_api_key,
                "supervisor_model_name":    supervisor_model_name,
                "support_provider":         support_provider,
                "support_api_key":          support_api_key,
                "support_model_name":       support_model_name,
                "whatsapp_phone_number_id": whatsapp_phone_number_id,
                "whatsapp_access_token":    whatsapp_access_token,
                "whatsapp_verify_token":    whatsapp_verify_token,
                "created_at":               time.time(),
            })
            await self._redis.setex(self._key(thread_id), REDIS_TTL, payload)
            logger.info(
                "[RedisRegistry] set_provider thread=%s lender=%s "
                "supervisor_provider=%s support_provider=%s "
                "supervisor_api_key_provided=%s support_api_key_provided=%s "
                "supervisor_model_provided=%s support_model_provided=%s "
                "whatsapp_phone_number_id=%s whatsapp_access_token_provided=%s ttl=%ds",
                thread_id, lender_id,
                supervisor_provider, support_provider,
                bool(supervisor_api_key), bool(support_api_key),
                bool(supervisor_model_name), bool(support_model_name),
                whatsapp_phone_number_id, bool(whatsapp_access_token),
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
                "user_id":                  data["user_id"],
                "lender_id":                data.get("lender_id"),
                "supervisor_provider":      data["supervisor_provider"],
                "supervisor_api_key":       data.get("supervisor_api_key"),
                "supervisor_model_name":    data.get("supervisor_model_name"),
                "support_provider":         data["support_provider"],
                "support_api_key":          data.get("support_api_key"),
                "support_model_name":       data.get("support_model_name"),
                "whatsapp_phone_number_id": data.get("whatsapp_phone_number_id"),
                "whatsapp_access_token":    data.get("whatsapp_access_token"),
                "whatsapp_verify_token":    data.get("whatsapp_verify_token"),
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

    async def set_phone_mapping(self, lender_id: str, phone_number: str, thread_id: str) -> None:
        try:
            await self._redis.setex(self._phone_key(lender_id, phone_number), REDIS_TTL, thread_id)
            logger.info(
                "[RedisRegistry] set_phone_mapping lender=%s phone=%s thread=%s ttl=%ds",
                lender_id, phone_number, thread_id, REDIS_TTL,
            )
        except Exception as e:
            logger.error(
                "[RedisRegistry] set_phone_mapping error lender=%s phone=%s thread=%s: %s\n%s",
                lender_id, phone_number, thread_id, e, traceback.format_exc(),
            )
            raise

    async def get_thread_by_phone(self, lender_id: str, phone_number: str) -> Optional[str]:
        try:
            thread_id = await self._redis.get(self._phone_key(lender_id, phone_number))
            if not thread_id:
                logger.warning(
                    "[RedisRegistry] get_thread_by_phone MISS lender=%s phone=%s",
                    lender_id, phone_number,
                )
                return None
            return thread_id
        except Exception as e:
            logger.error(
                "[RedisRegistry] get_thread_by_phone error lender=%s phone=%s: %s\n%s",
                lender_id, phone_number, e, traceback.format_exc(),
            )
            raise

    async def set_lender_phone_number_id(self, whatsapp_phone_number_id: str, lender_id: str) -> None:
        try:
            # No TTL — stable lender-level config
            await self._redis.set(self._lender_phone_number_key(whatsapp_phone_number_id), lender_id)
            logger.info(
                "[RedisRegistry] set_lender_phone_number_id phone_number_id=%s lender=%s",
                whatsapp_phone_number_id, lender_id,
            )
        except Exception as e:
            logger.error(
                "[RedisRegistry] set_lender_phone_number_id error phone_number_id=%s lender=%s: %s\n%s",
                whatsapp_phone_number_id, lender_id, e, traceback.format_exc(),
            )
            raise

    async def get_lender_by_phone_number_id(self, whatsapp_phone_number_id: str) -> Optional[str]:
        try:
            lender_id = await self._redis.get(self._lender_phone_number_key(whatsapp_phone_number_id))
            if not lender_id:
                logger.warning(
                    "[RedisRegistry] get_lender_by_phone_number_id MISS phone_number_id=%s",
                    whatsapp_phone_number_id,
                )
                return None
            return lender_id
        except Exception as e:
            logger.error(
                "[RedisRegistry] get_lender_by_phone_number_id error phone_number_id=%s: %s\n%s",
                whatsapp_phone_number_id, e, traceback.format_exc(),
            )
            raise

    async def close(self) -> None:
        try:
            await self._redis.aclose()
            logger.info("[RedisRegistry] connection closed")
        except Exception as e:
            logger.error("[RedisRegistry] close error: %s\n%s", e, traceback.format_exc())