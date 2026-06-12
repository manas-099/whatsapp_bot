"""
Chatwoot API service.

Handles:
  - Sending messages to a conversation
  - Setting conversation status (open / resolved)
  - Assigning agent / team for human handoff
  - Toggling Agent Bot on/off per conversation
"""
from __future__ import annotations

import logging
from typing import Optional

import httpx

from utils.config_loader import settings

logger = logging.getLogger(__name__)

BASE = f"{settings.chatwoot_base_url}/api/v1/accounts/{settings.chatwoot_account_id}"
HEADERS = {
    "api_access_token": settings.chatwoot_api_token,
    "Content-Type": "application/json",
}
TIMEOUT = httpx.Timeout(10.0)


# ── Send a text reply ──────────────────────────────────────────────────────────

async def send_message(conversation_id: int, text: str) -> bool:
    """POST a text message into a Chatwoot conversation (outgoing / bot reply)."""
    url = f"{BASE}/conversations/{conversation_id}/messages"
    payload = {
        "content": text,
        "message_type": "outgoing",
        "private": False,
    }
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(url, headers=HEADERS, json=payload)
            resp.raise_for_status()
            logger.info("Message sent to conv %s", conversation_id)
            return True
    except Exception as exc:
        logger.error("send_message failed conv %s: %s", conversation_id, exc)
        return False


# ── Human handoff ──────────────────────────────────────────────────────────────

async def handoff_to_human(conversation_id: int) -> bool:
    """
    Set conversation status → open so a human agent picks it up.
    Optionally assign a team — uncomment and set team_id if needed.
    """
    url = f"{BASE}/conversations/{conversation_id}/toggle_status"
    payload = {"status": "open"}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(url, headers=HEADERS, json=payload)
            resp.raise_for_status()
            logger.info("Conv %s handed off to human", conversation_id)
            return True
    except Exception as exc:
        logger.error("handoff_to_human failed conv %s: %s", conversation_id, exc)
        return False


async def assign_team(conversation_id: int, team_id: int) -> bool:
    """Assign a specific Chatwoot team to the conversation."""
    url = f"{BASE}/conversations/{conversation_id}/assignments"
    payload = {"team_id": team_id}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(url, headers=HEADERS, json=payload)
            resp.raise_for_status()
            return True
    except Exception as exc:
        logger.error("assign_team failed conv %s: %s", conversation_id, exc)
        return False


# ── Resolve (close) conversation ───────────────────────────────────────────────

async def resolve_conversation(conversation_id: int) -> bool:
    url = f"{BASE}/conversations/{conversation_id}/toggle_status"
    payload = {"status": "resolved"}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(url, headers=HEADERS, json=payload)
            resp.raise_for_status()
            logger.info("Conv %s resolved", conversation_id)
            return True
    except Exception as exc:
        logger.error("resolve_conversation failed conv %s: %s", conversation_id, exc)
        return False


# ── Get conversation details ───────────────────────────────────────────────────

async def get_conversation(conversation_id: int) -> Optional[dict]:
    url = f"{BASE}/conversations/{conversation_id}"
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.get(url, headers=HEADERS)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        logger.error("get_conversation failed %s: %s", conversation_id, exc)
        return None


# ── Send private note (internal, not visible to customer) ─────────────────────

async def add_private_note(conversation_id: int, text: str) -> bool:
    url = f"{BASE}/conversations/{conversation_id}/messages"
    payload = {
        "content": text,
        "message_type": "outgoing",
        "private": True,
    }
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(url, headers=HEADERS, json=payload)
            resp.raise_for_status()
            return True
    except Exception as exc:
        logger.error("add_private_note failed conv %s: %s", conversation_id, exc)
        return False
