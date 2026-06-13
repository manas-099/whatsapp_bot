from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from backend_3.registry.base import LLMRegistryBackend
from config import REDIS_TTL

logger = logging.getLogger(__name__)


class InMemoryRegistryBackend(LLMRegistryBackend):
    """
    Single-process in-memory registry.
    Safe for development and single-worker deployments.
    NOT safe for multi-worker or multi-server deployments.

    Structure:
      _providers:  {thread_id: {"provider": str, "user_id": str, "created_at": float, "expires_at": float}}
      _instances:  {thread_id: {"supervisor_llm": Any, "support_llm": Any}}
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
        """Remove expired entry and its instances."""
        if self._is_expired(thread_id):
            self._providers.pop(thread_id, None)
            self._instances.pop(thread_id, None)

    async def set_provider(
        self,
        thread_id: str,
        provider:  str,
        user_id:   str,
    ) -> None:
        now = time.time()
        self._providers[thread_id] = {
            "provider":   provider,
            "user_id":    user_id,
            "created_at": now,
            "expires_at": now + REDIS_TTL,   # reuse TTL config
        }
        logger.info(
            "[InMemoryRegistry] set_provider thread=%s provider=%s user=%s ttl=%ds",
            thread_id, provider, user_id, REDIS_TTL,
        )

    async def get_provider(self, thread_id: str) -> Optional[Dict[str, str]]:
        self._cleanup_expired(thread_id)
        entry = self._providers.get(thread_id)
        if not entry:
            logger.warning("[InMemoryRegistry] get_provider MISS thread=%s", thread_id)
            return None
        return {"provider": entry["provider"], "user_id": entry["user_id"]}

    async def set_llm_instances(
        self,
        thread_id: str,
        instances: Dict[str, Any],
    ) -> None:
        self._instances[thread_id] = instances
        logger.info(
            "[InMemoryRegistry] set_llm_instances thread=%s keys=%s",
            thread_id, list(instances.keys()),
        )

    async def get_llm_instances(self, thread_id: str) -> Optional[Dict[str, Any]]:
        self._cleanup_expired(thread_id)
        instances = self._instances.get(thread_id)
        if not instances:
            logger.warning("[InMemoryRegistry] get_llm_instances MISS thread=%s", thread_id)
            return None
        return instances

    async def exists(self, thread_id: str) -> bool:
        self._cleanup_expired(thread_id)
        return thread_id in self._providers

    async def delete(self, thread_id: str) -> None:
        self._providers.pop(thread_id, None)
        self._instances.pop(thread_id, None)
        logger.info("[InMemoryRegistry] deleted thread=%s", thread_id)