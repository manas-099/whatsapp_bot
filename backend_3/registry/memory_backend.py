from __future__ import annotations

import logging
import time
import traceback
from typing import Any, Dict, Optional

from backend_3.registry.base import LLMRegistryBackend
from backend_3.config import REDIS_TTL

logger = logging.getLogger(__name__)


class InMemoryRegistryBackend(LLMRegistryBackend):
    """
    Single-process in-memory registry.
    Safe for development and single-worker deployments.
    NOT safe for multi-worker or multi-server deployments.

    Structure:
      _providers: {
          thread_id: {
              "user_id":               str,
              "supervisor_provider":   str,
              "supervisor_api_key":    Optional[str],
              "supervisor_model_name": Optional[str],
              "support_provider":      str,
              "support_api_key":       Optional[str],
              "support_model_name":    Optional[str],
              "created_at":            float,
              "expires_at":            float,
          }
      }
      _instances: {thread_id: {"supervisor_llm": Any, "support_llm": Any}}
    """

    def __init__(self) -> None:
        self._providers: Dict[str, Dict[str, Any]] = {}
        self._instances: Dict[str, Dict[str, Any]] = {}

    def _is_expired(self, thread_id: str) -> bool:
        entry = self._providers.get(thread_id)
        if not entry:
            return True
        return time.time() > entry["expires_at"]

    def _cleanup_expired(self, thread_id: str) -> None:
        if self._is_expired(thread_id):
            self._providers.pop(thread_id, None)
            self._instances.pop(thread_id, None)
            logger.debug("[InMemoryRegistry] expired entry cleaned thread=%s", thread_id)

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
            now = time.time()
            self._providers[thread_id] = {
                "user_id":               user_id,
                "supervisor_provider":   supervisor_provider,
                "supervisor_api_key":    supervisor_api_key,
                "supervisor_model_name": supervisor_model_name,
                "support_provider":      support_provider,
                "support_api_key":       support_api_key,
                "support_model_name":    support_model_name,
                "created_at":            now,
                "expires_at":            now + REDIS_TTL,
            }
            logger.info(
                "[InMemoryRegistry] set_provider thread=%s "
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
                "[InMemoryRegistry] set_provider failed thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def get_provider(self, thread_id: str) -> Optional[Dict[str, Any]]:
        try:
            self._cleanup_expired(thread_id)
            entry = self._providers.get(thread_id)
            if not entry:
                logger.warning("[InMemoryRegistry] get_provider MISS thread=%s", thread_id)
                return None
            return {
                "user_id":               entry["user_id"],
                "supervisor_provider":   entry["supervisor_provider"],
                "supervisor_api_key":    entry.get("supervisor_api_key"),
                "supervisor_model_name": entry.get("supervisor_model_name"),
                "support_provider":      entry["support_provider"],
                "support_api_key":       entry.get("support_api_key"),
                "support_model_name":    entry.get("support_model_name"),
            }
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] get_provider error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def set_llm_instances(
        self,
        thread_id: str,
        instances: Dict[str, Any],
    ) -> None:
        try:
            self._instances[thread_id] = instances
            logger.info(
                "[InMemoryRegistry] set_llm_instances thread=%s keys=%s",
                thread_id, list(instances.keys()),
            )
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] set_llm_instances error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def get_llm_instances(self, thread_id: str) -> Optional[Dict[str, Any]]:
        try:
            self._cleanup_expired(thread_id)
            instances = self._instances.get(thread_id)
            if not instances:
                logger.warning(
                    "[InMemoryRegistry] get_llm_instances MISS thread=%s", thread_id
                )
                return None
            return instances
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] get_llm_instances error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def exists(self, thread_id: str) -> bool:
        try:
            self._cleanup_expired(thread_id)
            return thread_id in self._providers
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] exists error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def delete(self, thread_id: str) -> None:
        try:
            self._providers.pop(thread_id, None)
            self._instances.pop(thread_id, None)
            logger.info("[InMemoryRegistry] deleted thread=%s", thread_id)
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] delete error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise