from __future__ import annotations

import logging
import traceback
from typing import Any, Dict

from backend_3.registry.base import LLMRegistryBackend
from backend_3.agent_builder.graph_builder import (
    SupervisorOutput,
    _SUPPORT_TOOLS,
    LLMFailureError,
)
from utils.model_loader import ModelLoader

logger = logging.getLogger(__name__)

# Supported providers — add more here as you integrate new LLMs
SUPPORTED_PROVIDERS = {"gemini", "openai", "openrouter_liquidai"}


async def load_and_register_llms(
    thread_id: str,
    provider:  str,
    registry:  LLMRegistryBackend,
) -> Dict[str, Any]:
    """
    Loads LLM from provider name, binds tools/structured output,
    stores instances in registry under thread_id.

    Called:
      - At conversation start (POST /conversation/start)
      - On cache miss during message handling (server restart recovery)

    Returns loaded instances dict.
    Raises LLMFailureError on load failure.
    """
    if provider not in SUPPORTED_PROVIDERS:
        raise LLMFailureError(
            f"Unsupported LLM provider: '{provider}'. "
            f"Supported: {sorted(SUPPORTED_PROVIDERS)}"
        )

    try:
        logger.info(
            "[LLMLoader] loading provider=%s thread=%s",
            provider, thread_id,
        )
        llm_obj  = ModelLoader(model_provider=provider)
        base_llm = llm_obj.load_llm()

        instances = {
            "supervisor_llm": base_llm.with_structured_output(SupervisorOutput),
            "support_llm":    base_llm.bind_tools(_SUPPORT_TOOLS),
        }

        await registry.set_llm_instances(thread_id, instances)
        logger.info(
            "[LLMLoader] registered thread=%s provider=%s keys=%s",
            thread_id, provider, list(instances.keys()),
        )
        return instances

    except LLMFailureError:
        raise

    except Exception as e:
        logger.error(
            "[LLMLoader] failed to load provider=%s thread=%s: %s\n%s",
            provider, thread_id, e, traceback.format_exc(),
        )
        raise LLMFailureError(
            f"Failed to load LLM provider '{provider}' for thread={thread_id}: {e}"
        ) from e


async def get_llm_instances(
    thread_id: str,
    registry:  LLMRegistryBackend,
) -> Dict[str, Any]:
    """
    Gets LLM instances for thread_id.

    Flow:
      1. Check in-memory cache (registry.get_llm_instances)
         → HIT: return immediately
      2. MISS: check Redis/memory for provider name
         → FOUND: reload LLM, re-cache, return
      3. NOT FOUND: raise LLMFailureError — conversation doesn't exist
    """
    # Step 1 — cache hit
    instances = await registry.get_llm_instances(thread_id)
    if instances:
        logger.info("[LLMLoader] cache HIT thread=%s", thread_id)
        return instances

    # Step 2 — cache miss, reload from provider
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

    provider = provider_data["provider"]
    logger.info(
        "[LLMLoader] reloading LLM provider=%s thread=%s (cache miss recovery)",
        provider, thread_id,
    )
    return await load_and_register_llms(thread_id, provider, registry)