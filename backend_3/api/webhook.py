from __future__ import annotations

import hashlib
import hmac
import logging
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Request, Response
from langchain_core.messages import HumanMessage

from backend_3.agent_builder.graph_builder import LLMFailureError
from backend_3.config import META_APP_SECRET, META_VERIFY_TOKEN
from backend_3.registry.factory import get_registry
from backend_3.registry.llm_loader import get_llm_instances
from backend_3.services.whatsapp_sender import (
    WhatsAppSendError,
    send_text_messages,
)

logger   = logging.getLogger(__name__)
router   = APIRouter(prefix="/webhook", tags=["webhook"])
registry = get_registry()


# ═════════════════════════════════════════════════════════════════════════════
# GET — Meta webhook verification handshake
# ═════════════════════════════════════════════════════════════════════════════

@router.get("")
async def verify_webhook(request: Request):
    """
    Meta calls this once when you configure the webhook URL in App Dashboard.
    Must echo back hub.challenge if hub.verify_token matches.
    """
    params     = request.query_params
    mode       = params.get("hub.mode")
    token      = params.get("hub.verify_token")
    challenge  = params.get("hub.challenge")

    if mode == "subscribe" and token == META_VERIFY_TOKEN:
        logger.info("[WEBHOOK] verification succeeded")
        return Response(content=challenge, media_type="text/plain", status_code=200)

    logger.warning(
        "[WEBHOOK] verification failed — mode=%s token_match=%s",
        mode, token == META_VERIFY_TOKEN,
    )
    raise HTTPException(status_code=403, detail="Webhook verification failed.")


# ═════════════════════════════════════════════════════════════════════════════
# HMAC VERIFICATION
# ═════════════════════════════════════════════════════════════════════════════

def _verify_signature(raw_body: bytes, signature_header: Optional[str]) -> bool:
    """
    Verifies X-Hub-Signature-256 header against raw request body using META_APP_SECRET.
    Returns True if valid, False otherwise.
    """
    if not META_APP_SECRET:
        logger.warning("[WEBHOOK] META_APP_SECRET not set — skipping HMAC verification (dev mode)")
        return True

    if not signature_header or not signature_header.startswith("sha256="):
        logger.warning("[WEBHOOK] missing/malformed X-Hub-Signature-256 header")
        return False

    received_sig = signature_header.split("sha256=", 1)[1]
    expected_sig  = hmac.new(
        key=META_APP_SECRET.encode("utf-8"),
        msg=raw_body,
        digestmod=hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(received_sig, expected_sig)


# ═════════════════════════════════════════════════════════════════════════════
# PAYLOAD PARSING
# ═════════════════════════════════════════════════════════════════════════════

def _extract_messages(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extracts text messages from Meta webhook payload.

    Returns list of dicts:
        {
            "from":            sender wa_id (phone number, no '+'),
            "text":            message body,
            "wa_message_id":   Meta message id,
            "phone_number_id": the business phone_number_id that received it,
            "timestamp":       message timestamp (str, epoch seconds),
        }

    Non-text messages (image, audio, status updates, etc.) are skipped.
    Returns [] if payload has no extractable text messages.
    """
    extracted: List[Dict[str, Any]] = []

    try:
        entries = payload.get("entry", [])
        for entry in entries:
            for change in entry.get("changes", []):
                value = change.get("value", {})
                metadata        = value.get("metadata", {})
                phone_number_id = metadata.get("phone_number_id")

                for msg in value.get("messages", []):
                    if msg.get("type") != "text":
                        _log_skip(msg)
                        continue

                    extracted.append({
                        "from":            msg.get("from", ""),
                        "text":            msg.get("text", {}).get("body", ""),
                        "wa_message_id":   msg.get("id", f"wamid_{uuid.uuid4().hex[:8]}"),
                        "phone_number_id": phone_number_id,
                        "timestamp":       msg.get("timestamp", str(int(time.time()))),
                    })

    except Exception as e:
        logger.error("[WEBHOOK] payload parse error: %s\n%s", e, traceback.format_exc())
        return []

    return extracted


def _log_skip(msg: Dict[str, Any]) -> None:
    logger.info("[WEBHOOK] skipping non-text message type=%s id=%s", msg.get("type"), msg.get("id"))


# ═════════════════════════════════════════════════════════════════════════════
# POST — incoming messages
# ═════════════════════════════════════════════════════════════════════════════

@router.post("")
async def receive_webhook(
    request: Request,
    x_hub_signature_256: Optional[str] = Header(default=None, alias="X-Hub-Signature-256"),
):
    """
    Receives incoming WhatsApp messages from Meta.
    1. Verifies HMAC signature.
    2. Parses text messages out of payload.
    3. For each message:
       - Finds existing conversation (thread_id) for this 'from' number, or starts a new one.
       - Runs the LangGraph agent.
       - Sends reply back via WhatsApp sender.
    Always returns 200 to Meta (Meta retries aggressively on non-200).
    Errors are logged, not raised to Meta.
    """
    raw_body = await request.body()

    if not _verify_signature(raw_body, x_hub_signature_256):
        logger.error("[WEBHOOK] HMAC signature verification failed — rejecting")
        raise HTTPException(status_code=401, detail="Invalid signature.")

    try:
        payload = await request.json()
    except Exception as e:
        logger.error("[WEBHOOK] invalid JSON body: %s\n%s", e, traceback.format_exc())
        return {"status": "ignored", "reason": "invalid_json"}

    messages = _extract_messages(payload)
    if not messages:
        logger.info("[WEBHOOK] no text messages in payload — ignoring (likely status update)")
        return {"status": "ok"}

    agent = request.app.state.agent

    for msg in messages:
        await _process_incoming_message(agent, msg)

    return {"status": "ok"}


async def _process_incoming_message(agent, msg: Dict[str, Any]) -> None:
    """
    Processes a single incoming WhatsApp message end to end.
    Catches all exceptions — never lets a single message failure
    affect Meta's webhook response or other messages in the batch.
    """
    from_number     = msg["from"]
    text            = msg["text"]
    wa_message_id   = msg["wa_message_id"]
    phone_number_id = msg["phone_number_id"]

    try:
        thread_id = await _resolve_thread_id(phone_number_id, from_number)
        if not thread_id:
            return

        try:
            instances = await get_llm_instances(thread_id, registry)
        except LLMFailureError as e:
            logger.error(
                "[WEBHOOK] LLM fetch failed thread=%s from=%s: %s\n%s",
                thread_id, from_number, e, traceback.format_exc(),
            )
            return

        provider_meta = await registry.get_provider(thread_id)
        access_token       = (provider_meta or {}).get("whatsapp_access_token")
        wa_phone_number_id = (provider_meta or {}).get("whatsapp_phone_number_id") or phone_number_id
        lender_id          = (provider_meta or {}).get("lender_id", "")

        state = {
            "messages":                 [HumanMessage(content=text)],
            "user_id":                  from_number,
            "lender_id":                lender_id,
            "session_id":               thread_id,
            "wa_message_id":            wa_message_id,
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
            "current_state_prompt":     (provider_meta or {}).get("current_state_prompt") or "",
            "support_system_variables": (provider_meta or {}).get("support_system_variables") or {},
        }

        config = {"configurable": {"thread_id": thread_id}}

        try:
            result = await agent.ainvoke(state, config=config)
        except Exception as e:
            logger.error(
                "[WEBHOOK] agent error thread=%s from=%s: %s\n%s",
                thread_id, from_number, e, traceback.format_exc(),
            )
            return

        formatted_output = result.get("formatted_output")
        reply_messages = (
            formatted_output.formatted_messages
            if formatted_output else
            [result.get("final_response") or "I'm unable to process your request right now."]
        )

        try:
            await send_text_messages(
                to=from_number,
                messages=reply_messages,
                phone_number_id=wa_phone_number_id,
                access_token=access_token,
            )
        except WhatsAppSendError as e:
            logger.error(
                "[WEBHOOK] reply send failed thread=%s from=%s: %s",
                thread_id, from_number, e,
            )
            return

        logger.info("[WEBHOOK] processed thread=%s from=%s ok", thread_id, from_number)

    except Exception as e:
        logger.error(
            "[WEBHOOK] unexpected error processing message from=%s: %s\n%s",
            from_number, e, traceback.format_exc(),
        )


async def _resolve_thread_id(phone_number_id: str, from_number: str) -> Optional[str]:
    """
    Resolves an incoming WhatsApp message to an existing thread_id.

    Two-step lookup:
      1. whatsapp_phone_number_id (the business number that received the message)
         → lender_id  (registered at /conversation/start)
      2. (lender_id, from_number) → thread_id

    Returns None if either step fails — message is dropped (logged).
    """
    try:
        lender_id = await registry.get_lender_by_phone_number_id(phone_number_id)
        if not lender_id:
            logger.warning(
                "[WEBHOOK] no lender registered for phone_number_id=%s — message dropped",
                phone_number_id,
            )
            return None

        thread_id = await registry.get_thread_by_phone(lender_id, from_number)
        if not thread_id:
            logger.warning(
                "[WEBHOOK] no active conversation lender=%s from=%s — message dropped",
                lender_id, from_number,
            )
            return None

        return thread_id

    except Exception as e:
        logger.error(
            "[WEBHOOK] thread resolution failed phone_number_id=%s from=%s: %s",
            phone_number_id, from_number, e,
        )
        return None