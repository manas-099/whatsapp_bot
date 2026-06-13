from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class LLMRegistryBackend(ABC):
    """
    Abstract interface for LLM registry backends.

    Separation of concerns:
      - provider metadata (two LLMs: supervisor + support) → persisted in backend
      - llm instances (Dict[str, Any])                     → always in-memory cache
    """

    @abstractmethod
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
        """
        Store provider metadata for both LLMs under thread_id.
        api_key and model_name are optional — None means use env/config fallback.
        Sets TTL if applicable.
        """
        ...

    @abstractmethod
    async def get_provider(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """
        Returns {
            "user_id":               str,
            "supervisor_provider":   str,
            "supervisor_api_key":    Optional[str],
            "supervisor_model_name": Optional[str],
            "support_provider":      str,
            "support_api_key":       Optional[str],
            "support_model_name":    Optional[str],
        } or None if not found/expired.
        """
        ...

    @abstractmethod
    async def set_llm_instances(
        self,
        thread_id: str,
        instances: Dict[str, Any],
    ) -> None:
        """
        Store loaded LLM instances in-memory cache.
        Redis backend stores these in local process memory — not in Redis.
        """
        ...

    @abstractmethod
    async def get_llm_instances(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """
        Returns {"supervisor_llm": <obj>, "support_llm": <obj>} or None on cache miss.
        None means caller must reload from provider metadata.
        """
        ...

    @abstractmethod
    async def exists(self, thread_id: str) -> bool:
        """Returns True if thread_id has registered provider metadata."""
        ...

    @abstractmethod
    async def delete(self, thread_id: str) -> None:
        """Remove all registry data for a thread_id."""
        ...