from __future__ import annotations

import logging
import time
import uuid
import traceback
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend_3.registry.factory import get_registry
from backend_3.registry.llm_loader import (
    SUPPORTED_PROVIDERS,
    load_and_register_llms,
    get_llm_instances,
)
from backend_3.agent_builder.graph_builder import LLMFailureError
from langchain_core.messages import HumanMessage

logger   = logging.getLogger(__name__)
router   = APIRouter(prefix="/conversation", tags=["conversation"])
registry = get_registry()


# ═════════════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE SCHEMAS
# ═════════════════════════════════════════════════════════════════════════════

class StartConversationRequest(BaseModel):
    user_id:      str
    llm_provider: str = Field(..., description=f"One of: {sorted(SUPPORTED_PROVIDERS)}")


class StartConversationResponse(BaseModel):
    conversation_id: str
    llm_provider:    str
    user_id:         str
    created_at:      float
    message:         str


class SendMessageRequest(BaseModel):
    conversation_id:          str
    message:                  str
    current_state_prompt:     str
    support_system_variables: Dict[str, Any] = Field(default_factory=dict)


class SendMessageResponse(BaseModel):
    conversation_id: str
    reply:           str
    wa_send_failed:  bool


# ═════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

@router.post("/start", response_model=StartConversationResponse)
async def start_conversation(req: StartConversationRequest):
    """
    Called when user opens chat and picks LLM from dropdown.
    Loads LLM once, registers under thread_id.
    Returns conversation_id for all subsequent messages.
    """
    if req.llm_provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported provider '{req.llm_provider}'. Choose from: {sorted(SUPPORTED_PROVIDERS)}",
        )

    thread_id  = f"thread_{uuid.uuid4().hex[:12]}"
    created_at = time.time()

    try:
        # Save provider to Redis/memory
        await registry.set_provider(
            thread_id = thread_id,
            provider  = req.llm_provider,
            user_id   = req.user_id,
        )

        # Load LLM and cache instances under thread_id
        await load_and_register_llms(
            thread_id = thread_id,
            provider  = req.llm_provider,
            registry  = registry,
        )

        logger.info(
            "[/conversation/start] thread=%s provider=%s user=%s",
            thread_id, req.llm_provider, req.user_id,
        )
        return StartConversationResponse(
            conversation_id = thread_id,
            llm_provider    = req.llm_provider,
            user_id         = req.user_id,
            created_at      = created_at,
            message         = "Conversation started successfully.",
        )

    except LLMFailureError as e:
        logger.error(
            "[/conversation/start] LLM load failed provider=%s user=%s: %s\n%s",
            req.llm_provider, req.user_id, e, traceback.format_exc(),
        )
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:
        logger.error(
            "[/conversation/start] unexpected error: %s\n%s",
            e, traceback.format_exc(),
        )
        raise HTTPException(status_code=500, detail="Internal server error.")


@router.post("/message", response_model=SendMessageResponse)
async def send_message(req: SendMessageRequest, request: Request):
    """
    Called for every user message.
    - Gets compiled agent from app.state (built once at startup in main.py)
    - Looks up LLM instances from registry by conversation_id
    - Runs agent, returns reply
    """
    # ── Get agent built once at startup — no rebuild per request ─────────────
    agent = request.app.state.agent

    # ── Validate conversation exists ──────────────────────────────────────────
    if not await registry.exists(req.conversation_id):
        raise HTTPException(
            status_code=404,
            detail=(
                f"Conversation '{req.conversation_id}' not found or expired. "
                "Please start a new conversation."
            ),
        )

    # ── Get LLM instances — handles cache miss recovery automatically ─────────
    try:
        instances = await get_llm_instances(req.conversation_id, registry)
    except LLMFailureError as e:
        logger.error(
            "[/conversation/message] LLM fetch failed thread=%s: %s\n%s",
            req.conversation_id, e, traceback.format_exc(),
        )
        raise HTTPException(status_code=503, detail=str(e))

    # ── Build initial state ───────────────────────────────────────────────────
    state = {
        "messages":                 [HumanMessage(content=req.message)],
        "user_id":                  "user_001",       # TODO: get from auth/session
        "session_id":               req.conversation_id,
        "wa_message_id":            f"wamid_{uuid.uuid4().hex[:8]}",
        "timestamp":                time.time(),
        "supervisor":               None,
        "route":                    None,
        "tool_iterations":          0,
        "user_profile":             None,
        "short_term_ctx":           None,
        "safe":                     True,
        "pii_detected":             False,
        "blocked_reason":           None,
        "cleaned_response":         None,
        "formatted_output":         None,
        "error":                    None,
        "error_type":               None,
        "wa_send_failed":           False,
        "final_response":           None,
        "escalate":                 False,
        "support_system_prompt":    None,   # entry_node sets from build_graph closure
        "supervisor_system_prompt": None,   # entry_node sets from build_graph closure
        "current_state_prompt":     req.current_state_prompt,
        "support_system_variables": req.support_system_variables,
    }

    config = {"configurable": {"thread_id": req.conversation_id}}

    # ── Run agent ─────────────────────────────────────────────────────────────
    try:
        result         = await agent.ainvoke(state, config=config)
        reply          = result.get("final_response") or "I'm unable to process your request right now."
        wa_send_failed = result.get("wa_send_failed", False)

        logger.info(
            "[/conversation/message] thread=%s wa_send_failed=%s",
            req.conversation_id, wa_send_failed,
        )
        return SendMessageResponse(
            conversation_id = req.conversation_id,
            reply           = reply,
            wa_send_failed  = wa_send_failed,
        )

    except Exception as e:
        logger.error(
            "[/conversation/message] agent error thread=%s: %s\n%s",
            req.conversation_id, e, traceback.format_exc(),
        )
        raise HTTPException(status_code=500, detail="Agent processing error.")


@router.delete("/{conversation_id}")
async def end_conversation(conversation_id: str):
    """
    Explicitly end a conversation and clean up registry.
    Removes provider data from Redis/memory and LLM instance cache.
    """
    if not await registry.exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")

    await registry.delete(conversation_id)
    logger.info("[/conversation/delete] thread=%s deleted", conversation_id)
    return {"message": f"Conversation {conversation_id} ended."}