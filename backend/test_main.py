# backend/test_main.py

from __future__ import annotations

import logging
import sys
from typing import Optional

from fastapi import FastAPI, Request, HTTPException, status, Form
from fastapi.responses import JSONResponse, PlainTextResponse

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# ── Your modules ──────────────────────────────────────────────────────────────
from utils.config_loader import settings
from agent.agent_builder import build_agent, build_system_prompt
from utils.chatwoot_client import send_message, handoff_to_human, add_private_note
from utils.schemas import WebhookPayload

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    stream=sys.stdout,
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Build agent once at startup ───────────────────────────────────────────────
logger.info("Building agent...")
agent, memory = build_agent(save_graph_image=True)
logger.info("Agent ready ✓")

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="HDB WhatsApp Chatbot",
    version="1.0.0",
    docs_url="/docs" if settings.env != "production" else None,
    redoc_url=None,
)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.env}


# ── Core agent runner ─────────────────────────────────────────────────────────
async def run_agent(
    user_message: str,
    conversation_id: int,
    customer_data: dict,
) -> str:
    """
    Runs one turn of the LangGraph agent.
    thread_id = conversation_id → isolated memory per user.
    """
    config = {"configurable": {"thread_id": str(conversation_id)}}

    messages = [
        SystemMessage(content=build_system_prompt(customer_data, history=[])),
        HumanMessage(content=user_message),
    ]

    try:
        result = await agent.ainvoke({"messages": messages}, config=config)

        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                content = str(msg.content).strip()
                reply = content
                # Try to extract the 'text' key if content is a JSON or Python list/dict string
                if (content.startswith('[') and content.endswith(']')) or (content.startswith('{') and content.endswith('}')):
                    try:
                        import json
                        import ast
                        try:
                            data = json.loads(content)
                        except Exception:
                            data = ast.literal_eval(content)
                        
                        if isinstance(data, list) and len(data) > 0:
                            item = data[0]
                            if isinstance(item, list) and len(item) > 0:
                                item = item[0]
                            if isinstance(item, dict) and 'text' in item:
                                reply = str(item['text'])
                        elif isinstance(data, dict) and 'text' in data:
                            reply = str(data['text'])
                    except Exception as e:
                        logger.warning("Failed to parse structured agent reply: %s", e)

                # ── Detect tool results in message history ─────────────────
                for m in result["messages"]:
                    if hasattr(m, "content") and isinstance(m.content, str):
                        if "HANDOFF_TRIGGERED" in m.content:
                            logger.info("Conv %s → handing off to human", conversation_id)
                            await handoff_to_human(conversation_id)
                            await add_private_note(
                                conversation_id,
                                f"[BOT] Escalated to human. Trigger message: {user_message[:100]}"
                            )

                        if "CALLBACK_SCHEDULED" in m.content:
                            await add_private_note(
                                conversation_id,
                                f"[BOT] Callback scheduled. Customer message: {user_message[:100]}"
                            )

                return reply

        return "I'm sorry, I couldn't process your request right now."

    except Exception as exc:
        logger.error("Agent error conv=%s : %s", conversation_id, exc)
        return "I'm facing a technical issue. A team member will contact you shortly."


# ── Chatwoot Webhook ──────────────────────────────────────────────────────────
@app.post("/webhook")
async def webhook(request: Request):
    """
    Chatwoot Agent Bot fires POST here (JSON format).

    Flow:
      WhatsApp → Twilio → Chatwoot → POST /webhook (JSON)
          ↓
      run_agent()
          ↓
      Chatwoot API → Twilio → WhatsApp
    """

    # ── Parse raw JSON ────────────────────────────────────────────────────────
    try:
        raw = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body"
        )

    logger.debug("Chatwoot webhook raw payload: %s", raw)

    # ── Validate with Pydantic ────────────────────────────────────────────────
    try:
        payload = WebhookPayload(**raw)
    except Exception as exc:
        logger.warning("Payload validation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Payload error: {exc}"
        )

    # ── Filter 1: only message_created events ────────────────────────────────
    if payload.event != "message_created":
        return JSONResponse({"ignored": True, "reason": f"event={payload.event}"})

    # ── Filter 2: only incoming messages (from customer) ─────────────────────
    msg = payload.message
    if not msg:
        return JSONResponse({"ignored": True, "reason": "no message object"})

    if msg.message_type != "incoming":
        return JSONResponse({"ignored": True, "reason": f"message_type={msg.message_type}"})

    # ── Filter 3: non-empty content ───────────────────────────────────────────
    content = (msg.content or "").strip()
    if not content:
        return JSONResponse({"ignored": True, "reason": "empty content"})

    # ── Extract IDs ───────────────────────────────────────────────────────────
    conversation_id: int = payload.conversation.id if payload.conversation else 0
    if not conversation_id:
        return JSONResponse({"ignored": True, "reason": "no conversation_id"})

    phone: str = ""
    contact_name: str = "Customer"
    if payload.contact:
        phone = payload.contact.phone_number or ""
        contact_name = payload.contact.name or "Customer"

    logger.info(
        "Chatwoot | conv=%s | phone=%s | name=%s | msg=%s",
        conversation_id, phone, contact_name, content[:80]
    )

    # ── Build customer_data ───────────────────────────────────────────────────
    customer_data = {
        "name": contact_name,
        "phone": phone,
        "customer_id": "",
        "loan_account": "N/A",
        "emi_amount": "N/A",
        "outstanding_balance": "N/A",
        "due_date": "N/A",
        "overdue_days": 0,
        "language": "English",
    }

    # ── Run agent ─────────────────────────────────────────────────────────────
    reply = await run_agent(
        user_message=content,
        conversation_id=conversation_id,
        customer_data=customer_data,
    )

    logger.info("Chatwoot reply | conv=%s | reply=%s", conversation_id, reply[:80])

    # ── Send reply back via Chatwoot API ──────────────────────────────────────
    sent = await send_message(conversation_id, reply)

    if not sent:
        logger.error("Failed to send message to conv %s", conversation_id)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "reason": "chatwoot send failed"}
        )

    return JSONResponse({"status": "ok", "conversation_id": conversation_id})


# ── Twilio Webhook ────────────────────────────────────────────────────────────
@app.post("/twilio/webhook")
async def twilio_webhook(
    From: str = Form(...),
    Body: str = Form(...),
    To: str = Form(None),
):
    """
    Twilio fires POST here (form-encoded format).

    Flow:
      WhatsApp → Twilio → POST /twilio/webhook (form-encoded)
          ↓
      run_agent()
          ↓
      TwiML response → Twilio → WhatsApp
    """

    phone = From.replace("whatsapp:", "").strip()
    content = Body.strip()

    logger.info("Twilio | phone=%s | msg=%s", phone, content[:80])

    if not content:
        return PlainTextResponse("", status_code=200)

    # ── Build customer_data ───────────────────────────────────────────────────
    customer_data = {
        "name": "Customer",
        "phone": phone,
        "customer_id": "",
        "loan_account": "N/A",
        "emi_amount": "N/A",
        "outstanding_balance": "N/A",
        "due_date": "N/A",
        "overdue_days": 0,
        "language": "English",
    }

    # ── Use phone hash as conversation thread ID ──────────────────────────────
    conv_id = abs(hash(phone)) % (10**6) 

    # ── Run agent ─────────────────────────────────────────────────────────────
    reply = await run_agent(
        user_message=content,
        conversation_id=conv_id,
        customer_data=customer_data,
    )

    logger.info("Twilio reply | phone=%s | reply=%s", phone, reply[:80])

    # ── TwiML response ────────────────────────────────────────────────────────
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Message>{reply}</Message>
</Response>"""

    return PlainTextResponse(twiml, media_type="application/xml")


# ── Run locally ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.test_main:app", host="0.0.0.0", port=8000, reload=True)