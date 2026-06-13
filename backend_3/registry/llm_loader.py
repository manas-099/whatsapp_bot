from __future__ import annotations

import logging
import traceback
from typing import Any, Dict, Optional

from backend_3.registry.base import LLMRegistryBackend
from backend_3.agent_builder.graph_builder import (
    SupervisorOutput,
    _SUPPORT_TOOLS,
    LLMFailureError,
)
from utils.model_loader import ModelLoader, ModelLoaderError

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = {"gemini", "nvidia", "openrouter_liquidai"}


def _validate_provider(provider: str, role: str) -> None:
    """Raises LLMFailureError if provider is not supported."""
    if provider not in SUPPORTED_PROVIDERS:
        raise LLMFailureError(
            f"Unsupported {role} provider: '{provider}'. "
            f"Supported: {sorted(SUPPORTED_PROVIDERS)}"
        )


async def load_and_register_llms(
    thread_id:             str,
    registry:              LLMRegistryBackend,
    supervisor_provider:   str,
    support_provider:      str,
    supervisor_api_key:    Optional[str] = None,
    supervisor_model_name: Optional[str] = None,
    support_api_key:       Optional[str] = None,
    support_model_name:    Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads two separate LLMs — one for supervisor, one for support agent.
    Each can have its own provider, api_key, and model_name.

    api_key and model_name are optional per LLM:
      - If provided → used directly (UI-supplied)
      - If None     → ModelLoader reads from env / config.yaml

    Called:
      - At conversation start (POST /conversation/start)
      - On cache miss during message handling (server restart recovery)

    Raises LLMFailureError on any failure.
    """
    _validate_provider(supervisor_provider, "supervisor")
    _validate_provider(support_provider, "support")

    # ── Load supervisor LLM ───────────────────────────────────────────────────
    try:
        logger.info(
            "[LLMLoader] loading supervisor_provider=%s thread=%s "
            "api_key_provided=%s model_name_provided=%s",
            supervisor_provider, thread_id,
            bool(supervisor_api_key), bool(supervisor_model_name),
        )
        supervisor_loader = ModelLoader(
            model_provider = supervisor_provider,
            api_key        = supervisor_api_key,
            model_name     = supervisor_model_name,
        )
        supervisor_base = supervisor_loader.load_llm()
        supervisor_llm  = supervisor_base.with_structured_output(SupervisorOutput)

    except ModelLoaderError as e:
        logger.error(
            "[LLMLoader] supervisor LLM load failed provider=%s thread=%s: %s\n%s",
            supervisor_provider, thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Failed to load supervisor LLM '{supervisor_provider}' "
            f"for thread={thread_id}: {e}"
        ) from e
    except Exception as e:
        logger.error(
            "[LLMLoader] unexpected error loading supervisor provider=%s thread=%s: %s\n%s",
            supervisor_provider, thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Unexpected error loading supervisor LLM '{supervisor_provider}': {e}"
        ) from e

    # ── Load support LLM ──────────────────────────────────────────────────────
    try:
        logger.info(
            "[LLMLoader] loading support_provider=%s thread=%s "
            "api_key_provided=%s model_name_provided=%s",
            support_provider, thread_id,
            bool(support_api_key), bool(support_model_name),
        )
        support_loader = ModelLoader(
            model_provider = support_provider,
            api_key        = support_api_key,
            model_name     = support_model_name,
        )
        support_base = support_loader.load_llm()
        support_llm  = support_base.bind_tools(_SUPPORT_TOOLS)

    except ModelLoaderError as e:
        logger.error(
            "[LLMLoader] support LLM load failed provider=%s thread=%s: %s\n%s",
            support_provider, thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Failed to load support LLM '{support_provider}' "
            f"for thread={thread_id}: {e}"
        ) from e
    except Exception as e:
        logger.error(
            "[LLMLoader] unexpected error loading support provider=%s thread=%s: %s\n%s",
            support_provider, thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Unexpected error loading support LLM '{support_provider}': {e}"
        ) from e

    # ── Cache instances ───────────────────────────────────────────────────────
    try:
        instances = {
            "supervisor_llm": supervisor_llm,
            "support_llm":    support_llm,
        }
        await registry.set_llm_instances(thread_id, instances)
        logger.info(
            "[LLMLoader] registered thread=%s supervisor=%s support=%s",
            thread_id, supervisor_provider, support_provider,
        )
        return instances

    except Exception as e:
        logger.error(
            "[LLMLoader] failed to cache instances thread=%s: %s\n%s",
            thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Failed to cache LLM instances for thread={thread_id}: {e}"
        ) from e


async def get_llm_instances(
    thread_id: str,
    registry:  LLMRegistryBackend,
) -> Dict[str, Any]:
    """
    Gets LLM instances for thread_id.

    Flow:
      1. Check in-memory cache → HIT: return immediately
      2. MISS: read provider metadata from Redis/memory
         → FOUND: reload both LLMs using stored metadata, re-cache, return
      3. NOT FOUND: raise LLMFailureError — conversation doesn't exist
    """
    try:
        # Step 1 — cache hit
        instances = await registry.get_llm_instances(thread_id)
        if instances:
            logger.info("[LLMLoader] cache HIT thread=%s", thread_id)
            return instances

        # Step 2 — cache miss, reload from stored provider metadata
        logger.warning(
            "[LLMLoader] cache MISS thread=%s — checking provider store",
            thread_id,
        )
        provider_data = await registry.get_provider(thread_id)
        if not provider_data:
            raise LLMFailureError(
                f"No conversation found for thread_id={thread_id}. "
                "Please start a new conversation."
            )

        logger.info(
            "[LLMLoader] cache miss recovery thread=%s "
            "supervisor=%s support=%s",
            thread_id,
            provider_data["supervisor_provider"],
            provider_data["support_provider"],
        )

        return await load_and_register_llms(
            thread_id             = thread_id,
            registry              = registry,
            supervisor_provider   = provider_data["supervisor_provider"],
            supervisor_api_key    = provider_data.get("supervisor_api_key"),
            supervisor_model_name = provider_data.get("supervisor_model_name"),
            support_provider      = provider_data["support_provider"],
            support_api_key       = provider_data.get("support_api_key"),
            support_model_name    = provider_data.get("support_model_name"),
        )

    except LLMFailureError:
        raise
    except Exception as e:
        logger.error(
            "[LLMLoader] get_llm_instances error thread=%s: %s\n%s",
            thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Unexpected error fetching LLM instances for thread={thread_id}: {e}"
        ) from e