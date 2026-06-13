from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class LLMRegistryBackend(ABC):
    """
    Abstract interface for LLM registry backends.
    Both InMemory and Redis implement this — agent code never touches backend directly.

    Separation of concerns:
      - provider name  (str)          → persisted in backend (Redis) or dict (memory)
      - llm instances  (Dict[str,Any])→ always in-memory cache (not serializable)
    """

    @abstractmethod
    async def set_provider(
        self,
        thread_id: str,
        provider:  str,
        user_id:   str,
    ) -> None:
        """Store provider name + user_id for a thread. Sets TTL if applicable."""
        ...

    @abstractmethod
    async def get_provider(self, thread_id: str) -> Optional[Dict[str, str]]:
        """
        Returns {"provider": "gemini", "user_id": "user_001"} or None if not found.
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
        Redis backend still stores these in local memory — not in Redis.
        """
        ...

    @abstractmethod
    async def get_llm_instances(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """
        Returns {"supervisor_llm": <obj>, "support_llm": <obj>} or None on cache miss.
        None means caller must reload from provider name.
        """
        ...

    @abstractmethod
    async def exists(self, thread_id: str) -> bool:
        """Returns True if thread_id has a registered provider."""
        ...

    @abstractmethod
    async def delete(self, thread_id: str) -> None:
        """Remove all registry data for a thread_id."""
        ...