from __future__ import annotations

import logging
import time
import traceback
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from backend_3.agent_builder.graph_builder import LLMFailureError
from backend_3.registry.factory import get_registry
from backend_3.registry.llm_loader import (
    SUPPORTED_PROVIDERS,
    get_llm_instances,
    load_and_register_llms,
)
from backend_3.services.whatsapp_sender import (
    WhatsAppSendError,
    validate_whatsapp_credentials,
)

logger   = logging.getLogger(__name__)
router   = APIRouter(prefix="/conversation", tags=["conversation"])
registry = get_registry()


# ═════════════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE SCHEMAS
# ═════════════════════════════════════════════════════════════════════════════

class StartConversationRequest(BaseModel):
    user_id:   str
    lender_id: str = Field(..., description="Lender/tenant identifier, e.g. 'TVS', 'HDBFS', 'SATIN'")

    # Supervisor LLM config
    supervisor_provider:   str            = Field(..., description=f"One of: {sorted(SUPPORTED_PROVIDERS)}")
    supervisor_api_key:    Optional[str]  = Field(default=None, description="Supervisor API key. Falls back to server env if not provided.")
    supervisor_model_name: Optional[str]  = Field(default=None, description="Supervisor model name. Falls back to config.yaml if not provided.")

    # Support LLM config
    support_provider:      str            = Field(..., description=f"One of: {sorted(SUPPORTED_PROVIDERS)}")
    support_api_key:       Optional[str]  = Field(default=None, description="Support API key. Falls back to server env if not provided.")
    support_model_name:    Optional[str]  = Field(default=None, description="Support model name. Falls back to config.yaml if not provided.")

    # WhatsApp credentials (lender brings their own Meta API)
    whatsapp_phone_number_id: Optional[str] = Field(default=None, description="Lender's Meta WhatsApp phone_number_id. Falls back to server default if not provided.")
    whatsapp_access_token:    Optional[str] = Field(default=None, description="Lender's Meta WhatsApp access token. Falls back to server default if not provided.")
    whatsapp_verify_token:    Optional[str] = Field(default=None, description="Lender's Meta webhook verify token, if different per lender.")

    # The customer's WhatsApp number this conversation is for (used for phone→thread mapping)
    customer_whatsapp_number: Optional[str] = Field(default=None, description="Customer's WhatsApp number (E.164, no '+'). Required for incoming webhook routing.")


class StartConversationResponse(BaseModel):
    conversation_id:          str
    user_id:                  str
    lender_id:                str
    created_at:               float
    supervisor_provider:      str
    support_provider:         str
    supervisor_key_source:    str   # "ui" or "env"
    support_key_source:       str   # "ui" or "env"
    supervisor_model_source:  str   # "ui" or "config"
    support_model_source:     str   # "ui" or "config"
    whatsapp_key_source:      str   # "ui" or "env"
    phone_mapping_set:        bool
    whatsapp_validated:        bool
    whatsapp_validation_skipped: bool
    message:                  str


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
    Called when user opens chat and picks LLMs from UI dropdowns.
    Accepts separate supervisor + support provider, api_key, model_name.
    Falls back to server env / config.yaml if not provided.
    Loads both LLMs once, registers under thread_id.

    Optionally accepts lender's own WhatsApp credentials and the customer's
    WhatsApp number — sets up phone→thread mapping so incoming webhook
    messages can be routed back to this conversation.

    WhatsApp credentials are validated against Meta's API on first
    registration per lender (whatsapp_phone_number_id). If already
    registered, validation is skipped.

    Returns conversation_id for all subsequent messages.
    """
    # Validate both providers
    if req.supervisor_provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported supervisor provider '{req.supervisor_provider}'. "
                   f"Choose from: {sorted(SUPPORTED_PROVIDERS)}",
        )
    if req.support_provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported support provider '{req.support_provider}'. "
                   f"Choose from: {sorted(SUPPORTED_PROVIDERS)}",
        )

    thread_id  = f"thread_{uuid.uuid4().hex[:12]}"
    created_at = time.time()

    try:
        # Store full metadata for both LLMs + WhatsApp credentials
        await registry.set_provider(
            thread_id                = thread_id,
            user_id                  = req.user_id,
            lender_id                = req.lender_id,
            supervisor_provider      = req.supervisor_provider,
            supervisor_api_key       = req.supervisor_api_key,
            supervisor_model_name    = req.supervisor_model_name,
            support_provider         = req.support_provider,
            support_api_key          = req.support_api_key,
            support_model_name       = req.support_model_name,
            whatsapp_phone_number_id = req.whatsapp_phone_number_id,
            whatsapp_access_token    = req.whatsapp_access_token,
            whatsapp_verify_token    = req.whatsapp_verify_token,
        )

        # Load and cache both LLM instances
        await load_and_register_llms(
            thread_id             = thread_id,
            registry              = registry,
            supervisor_provider   = req.supervisor_provider,
            supervisor_api_key    = req.supervisor_api_key,
            supervisor_model_name = req.supervisor_model_name,
            support_provider      = req.support_provider,
            support_api_key       = req.support_api_key,
            support_model_name    = req.support_model_name,
        )

        # Set up phone → thread mapping for incoming webhook routing
        phone_mapping_set = False
        if req.customer_whatsapp_number:
            await registry.set_phone_mapping(
                lender_id    = req.lender_id,
                phone_number = req.customer_whatsapp_number,
                thread_id    = thread_id,
            )
            phone_mapping_set = True

        # ── Register + validate lender's whatsapp_phone_number_id → lender_id ──
        whatsapp_validated          = False
        whatsapp_validation_skipped = False

        if req.whatsapp_phone_number_id and req.whatsapp_access_token:
            already_registered = await registry.get_lender_by_phone_number_id(
                req.whatsapp_phone_number_id
            )

            if already_registered:
                whatsapp_validation_skipped = True
                logger.info(
                    "[/conversation/start] phone_number_id=%s already registered to lender=%s — skipping re-validation",
                    req.whatsapp_phone_number_id, already_registered,
                )
            else:
                try:
                    phone_meta = await validate_whatsapp_credentials(
                        phone_number_id = req.whatsapp_phone_number_id,
                        access_token    = req.whatsapp_access_token,
                    )
                    whatsapp_validated = True
                    logger.info(
                        "[/conversation/start] WhatsApp credentials validated lender=%s display_number=%s",
                        req.lender_id, phone_meta.get("display_phone_number"),
                    )
                except WhatsAppSendError as e:
                    logger.error(
                        "[/conversation/start] WhatsApp credential validation failed lender=%s: %s",
                        req.lender_id, e,
                    )
                    raise HTTPException(
                        status_code=400,
                        detail=f"WhatsApp credential validation failed: {e}",
                    )

                await registry.set_lender_phone_number_id(
                    whatsapp_phone_number_id = req.whatsapp_phone_number_id,
                    lender_id                = req.lender_id,
                )

        elif req.whatsapp_phone_number_id and not req.whatsapp_access_token:
            logger.warning(
                "[/conversation/start] whatsapp_phone_number_id provided without access_token — "
                "skipping lender registration lender=%s phone_number_id=%s",
                req.lender_id, req.whatsapp_phone_number_id,
            )

        # Tell UI which source was used for each field
        supervisor_key_source   = "ui"     if req.supervisor_api_key    else "env"
        support_key_source      = "ui"     if req.support_api_key       else "env"
        supervisor_model_source = "ui"     if req.supervisor_model_name else "config"
        support_model_source    = "ui"     if req.support_model_name    else "config"
        whatsapp_key_source     = "ui"     if req.whatsapp_access_token else "env"

        logger.info(
            "[/conversation/start] thread=%s user=%s lender=%s "
            "supervisor=%s(key=%s,model=%s) support=%s(key=%s,model=%s) "
            "whatsapp_key_source=%s phone_mapping_set=%s "
            "whatsapp_validated=%s whatsapp_validation_skipped=%s",
            thread_id, req.user_id, req.lender_id,
            req.supervisor_provider, supervisor_key_source, supervisor_model_source,
            req.support_provider, support_key_source, support_model_source,
            whatsapp_key_source, phone_mapping_set,
            whatsapp_validated, whatsapp_validation_skipped,
        )

        return StartConversationResponse(
            conversation_id              = thread_id,
            user_id                      = req.user_id,
            lender_id                    = req.lender_id,
            created_at                   = created_at,
            supervisor_provider          = req.supervisor_provider,
            support_provider             = req.support_provider,
            supervisor_key_source        = supervisor_key_source,
            support_key_source           = support_key_source,
            supervisor_model_source      = supervisor_model_source,
            support_model_source         = support_model_source,
            whatsapp_key_source          = whatsapp_key_source,
            phone_mapping_set            = phone_mapping_set,
            whatsapp_validated           = whatsapp_validated,
            whatsapp_validation_skipped  = whatsapp_validation_skipped,
            message                      = "Conversation started successfully.",
        )

    except HTTPException:
        raise

    except LLMFailureError as e:
        logger.error(
            "[/conversation/start] LLM load failed user=%s: %s\n%s",
            req.user_id, e, traceback.format_exc(),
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
    Gets compiled agent from app.state (built once at startup).
    Looks up LLM instances from registry by conversation_id.
    Runs agent, returns reply.
    """
    agent = request.app.state.agent

    if not await registry.exists(req.conversation_id):
        raise HTTPException(
            status_code=404,
            detail=(
                f"Conversation '{req.conversation_id}' not found or expired. "
                "Please start a new conversation."
            ),
        )

    try:
        instances = await get_llm_instances(req.conversation_id, registry)
    except LLMFailureError as e:
        logger.error(
            "[/conversation/message] LLM fetch failed thread=%s: %s\n%s",
            req.conversation_id, e, traceback.format_exc(),
        )
        raise HTTPException(status_code=503, detail=str(e))

    provider_meta = await registry.get_provider(req.conversation_id)

    state = {
        "messages":                 [HumanMessage(content=req.message)],
        "user_id":                  "user_001",   # TODO: get from auth/session
        "lender_id":                (provider_meta or {}).get("lender_id", ""),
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
        "support_system_prompt":    None,
        "supervisor_system_prompt": None,
        "current_state_prompt":     req.current_state_prompt,
        "support_system_variables": req.support_system_variables,
    }

    config = {"configurable": {"thread_id": req.conversation_id}}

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
    """Explicitly end a conversation and clean up registry."""
    if not await registry.exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")

    await registry.delete(conversation_id)
    logger.info("[/conversation/delete] thread=%s deleted", conversation_id)
    return {"message": f"Conversation {conversation_id} ended."}