from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class LLMRegistryBackend(ABC):
    """
    Abstract interface for LLM registry backends.

    Separation of concerns:
      - provider metadata (two LLMs: supervisor + support) → persisted in backend
      - lender_id + WhatsApp credentials (per lender/thread) → persisted in backend
      - phone → thread_id mapping, scoped per lender         → persisted in backend
      - phone_number_id → lender_id mapping                  → persisted in backend
      - llm instances (Dict[str, Any])                       → always in-memory cache
    """

    @abstractmethod
    async def set_provider(
        self,
        thread_id:               str,
        user_id:                 str,
        lender_id:               str,
        supervisor_provider:     str,
        support_provider:        str,
        supervisor_api_key:      Optional[str] = None,
        supervisor_model_name:   Optional[str] = None,
        support_api_key:         Optional[str] = None,
        support_model_name:      Optional[str] = None,
        whatsapp_phone_number_id: Optional[str] = None,
        whatsapp_access_token:    Optional[str] = None,
        whatsapp_verify_token:    Optional[str] = None,
    ) -> None:
        """
        Store provider metadata for both LLMs + lender_id + WhatsApp credentials
        under thread_id. api_key, model_name, and whatsapp_* fields are optional —
        None means use env/config fallback. Sets TTL if applicable.
        """
        ...

    @abstractmethod
    async def get_provider(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """
        Returns {
            "user_id":                 str,
            "lender_id":               str,
            "supervisor_provider":     str,
            "supervisor_api_key":      Optional[str],
            "supervisor_model_name":   Optional[str],
            "support_provider":        str,
            "support_api_key":         Optional[str],
            "support_model_name":      Optional[str],
            "whatsapp_phone_number_id": Optional[str],
            "whatsapp_access_token":    Optional[str],
            "whatsapp_verify_token":    Optional[str],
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

    @abstractmethod
    async def set_phone_mapping(self, lender_id: str, phone_number: str, thread_id: str) -> None:
        """
        Maps an incoming WhatsApp 'from' number, scoped to a lender, to a thread_id.
        Lender-scoped because the same customer phone number could exist under
        multiple lenders' CRMs without collision.
        Used by webhook to resolve which conversation an incoming message belongs to.
        Sets same TTL as provider metadata.
        """
        ...

    @abstractmethod
    async def get_thread_by_phone(self, lender_id: str, phone_number: str) -> Optional[str]:
        """
        Returns thread_id for a given (lender_id, phone_number) pair, or None if
        no active conversation mapping exists / expired.
        """
        ...

    @abstractmethod
    async def set_lender_phone_number_id(self, whatsapp_phone_number_id: str, lender_id: str) -> None:
        """
        Maps a lender's Meta whatsapp_phone_number_id (the business's WhatsApp number)
        to lender_id. Used by webhook to identify which lender an incoming Meta
        webhook payload belongs to, before resolving the customer's thread.
        No TTL — this is a stable lender-level config, persists until explicitly removed.
        """
        ...

    @abstractmethod
    async def get_lender_by_phone_number_id(self, whatsapp_phone_number_id: str) -> Optional[str]:
        """
        Returns lender_id for a given Meta whatsapp_phone_number_id, or None if
        not registered.
        """
        ...