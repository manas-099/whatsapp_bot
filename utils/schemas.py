from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel


# ── Chatwoot Webhook Payload ───────────────────────────────────────────────────

class ChatwootContact(BaseModel):
    id: int
    name: Optional[str] = None
    phone_number: Optional[str] = None
    email: Optional[str] = None


class ChatwootConversation(BaseModel):
    id: int
    status: Optional[str] = None
    inbox_id: Optional[int] = None


class ChatwootMessage(BaseModel):
    id: int
    content: Optional[str] = None
    message_type: Optional[str] = None   # "incoming" | "outgoing" | "activity"
    created_at: Optional[int] = None


class WebhookPayload(BaseModel):
    event: str                           # "message_created" etc.
    message: Optional[ChatwootMessage] = None
    conversation: Optional[ChatwootConversation] = None
    contact: Optional[ChatwootContact] = None

    # Allow extra fields Chatwoot sends that we don't need
    model_config = {"extra": "allow"}


# ── CRM Customer Context ───────────────────────────────────────────────────────

class CustomerContext(BaseModel):
    customer_id: Optional[str] = None
    name: Optional[str] = None
    phone: Optional[str] = None
    emi_amount: Optional[float] = None
    outstanding_balance: Optional[float] = None
    due_date: Optional[str] = None
    ptp_url: Optional[str] = None        # Payment link URL
    loan_account: Optional[str] = None
    overdue_days: Optional[int] = None
    found: bool = True                   # False if customer not found in CRM


# ── LLM Response ──────────────────────────────────────────────────────────────

class LLMIntent(BaseModel):
    action: str                          # send_reply | payment_link | human_handoff | schedule_callback
    reply_text: str                      # The actual message to send to customer
    payment_link: Optional[str] = None  # Populated if action == payment_link
    callback_time: Optional[str] = None # Populated if action == schedule_callback  e.g. "+1hr" | "next_morning"
    reason: Optional[str] = None        # Internal reason for handoff / callback


# ── Session ───────────────────────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    role: str       # "user" | "assistant"
    content: str


class SessionData(BaseModel):
    conversation_id: int
    contact_phone: Optional[str] = None
    customer_context: Optional[CustomerContext] = None
    history: list[ConversationTurn] = []
    last_intent: Optional[str] = None
    callback_scheduled: bool = False
