from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from backend_3.registry.base import LLMRegistryBackend
from backend_3.config import REGISTRY_BACKEND

logger = logging.getLogger(__name__)

# ── Singleton registry instance ───────────────────────────────────────────────
_registry_instance: Optional[LLMRegistryBackend] = None


def get_registry() -> LLMRegistryBackend:
    """
    Returns singleton registry backend based on REGISTRY_BACKEND config.
    Call once at startup — reuse everywhere.
    """
    global _registry_instance

    if _registry_instance is not None:
        return _registry_instance

    if REGISTRY_BACKEND == "redis":
        from backend_3.registry.redis_backend import RedisRegistryBackend
        _registry_instance = RedisRegistryBackend()
        logger.info("[RegistryFactory] using RedisRegistryBackend")
    else:
        from backend_3.registry.memory_backend import InMemoryRegistryBackend
        _registry_instance = InMemoryRegistryBackend()
        logger.info("[RegistryFactory] using InMemoryRegistryBackend")

    return _registry_instance