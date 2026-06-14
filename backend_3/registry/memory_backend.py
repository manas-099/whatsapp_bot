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
              "created_at":              float,
              "expires_at":              float,
          }
      }
      _instances: {thread_id: {"supervisor_llm": Any, "support_llm": Any}}
      _phone_map: {"{lender_id}:{phone_number}": {"thread_id": str, "expires_at": float}}
      _lender_phone_number_map: {whatsapp_phone_number_id: lender_id}   # no TTL — stable config
    """

    def __init__(self) -> None:
        self._providers: Dict[str, Dict[str, Any]] = {}
        self._instances: Dict[str, Dict[str, Any]] = {}
        self._phone_map: Dict[str, Dict[str, Any]] = {}
        self._lender_phone_number_map: Dict[str, str] = {}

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

    def _phone_key(self, lender_id: str, phone_number: str) -> str:
        return f"{lender_id}:{phone_number}"

    def _is_phone_expired(self, phone_key: str) -> bool:
        entry = self._phone_map.get(phone_key)
        if not entry:
            return True
        return time.time() > entry["expires_at"]

    def _cleanup_expired_phone(self, phone_key: str) -> None:
        if self._is_phone_expired(phone_key):
            self._phone_map.pop(phone_key, None)
            logger.debug("[InMemoryRegistry] expired phone mapping cleaned key=%s", phone_key)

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
            now = time.time()
            self._providers[thread_id] = {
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
                "created_at":               now,
                "expires_at":               now + REDIS_TTL,
            }
            logger.info(
                "[InMemoryRegistry] set_provider thread=%s lender=%s "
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
                "user_id":                  entry["user_id"],
                "lender_id":                entry["lender_id"],
                "supervisor_provider":      entry["supervisor_provider"],
                "supervisor_api_key":       entry.get("supervisor_api_key"),
                "supervisor_model_name":    entry.get("supervisor_model_name"),
                "support_provider":         entry["support_provider"],
                "support_api_key":          entry.get("support_api_key"),
                "support_model_name":       entry.get("support_model_name"),
                "whatsapp_phone_number_id": entry.get("whatsapp_phone_number_id"),
                "whatsapp_access_token":    entry.get("whatsapp_access_token"),
                "whatsapp_verify_token":    entry.get("whatsapp_verify_token"),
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
            # Clean up any phone mappings pointing to this thread
            stale_keys = [
                key for key, entry in self._phone_map.items()
                if entry.get("thread_id") == thread_id
            ]
            for key in stale_keys:
                self._phone_map.pop(key, None)
            logger.info("[InMemoryRegistry] deleted thread=%s", thread_id)
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] delete error thread=%s: %s\n%s",
                thread_id, e, traceback.format_exc(),
            )
            raise

    async def set_phone_mapping(self, lender_id: str, phone_number: str, thread_id: str) -> None:
        try:
            now = time.time()
            key = self._phone_key(lender_id, phone_number)
            self._phone_map[key] = {
                "thread_id":  thread_id,
                "expires_at": now + REDIS_TTL,
            }
            logger.info(
                "[InMemoryRegistry] set_phone_mapping lender=%s phone=%s thread=%s ttl=%ds",
                lender_id, phone_number, thread_id, REDIS_TTL,
            )
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] set_phone_mapping error lender=%s phone=%s thread=%s: %s\n%s",
                lender_id, phone_number, thread_id, e, traceback.format_exc(),
            )
            raise

    async def get_thread_by_phone(self, lender_id: str, phone_number: str) -> Optional[str]:
        try:
            key = self._phone_key(lender_id, phone_number)
            self._cleanup_expired_phone(key)
            entry = self._phone_map.get(key)
            if not entry:
                logger.warning(
                    "[InMemoryRegistry] get_thread_by_phone MISS lender=%s phone=%s",
                    lender_id, phone_number,
                )
                return None
            return entry["thread_id"]
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] get_thread_by_phone error lender=%s phone=%s: %s\n%s",
                lender_id, phone_number, e, traceback.format_exc(),
            )
            raise

    async def set_lender_phone_number_id(self, whatsapp_phone_number_id: str, lender_id: str) -> None:
        try:
            self._lender_phone_number_map[whatsapp_phone_number_id] = lender_id
            logger.info(
                "[InMemoryRegistry] set_lender_phone_number_id phone_number_id=%s lender=%s",
                whatsapp_phone_number_id, lender_id,
            )
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] set_lender_phone_number_id error phone_number_id=%s lender=%s: %s\n%s",
                whatsapp_phone_number_id, lender_id, e, traceback.format_exc(),
            )
            raise

    async def get_lender_by_phone_number_id(self, whatsapp_phone_number_id: str) -> Optional[str]:
        try:
            lender_id = self._lender_phone_number_map.get(whatsapp_phone_number_id)
            if not lender_id:
                logger.warning(
                    "[InMemoryRegistry] get_lender_by_phone_number_id MISS phone_number_id=%s",
                    whatsapp_phone_number_id,
                )
                return None
            return lender_id
        except Exception as e:
            logger.error(
                "[InMemoryRegistry] get_lender_by_phone_number_id error phone_number_id=%s: %s\n%s",
                whatsapp_phone_number_id, e, traceback.format_exc(),
            )
            raise