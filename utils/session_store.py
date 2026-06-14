"""
Session store — Redis in production, in-memory dict for local dev.

Key  : conv:{conversation_id}
Value: JSON-serialised SessionData
TTL  : settings.session_ttl_seconds  (default 1 hour)
"""

from __future__ import annotations
from aiohttp import client_middleware_digest_auth
from typing import cast
from typing import Awaitable
import json
import logging
from typing import Optional

import redis.asyncio as aioredis

from utils.config_loader  import settings
from utils.schemas import SessionData, ConversationTurn, CustomerContext

logger = logging.getLogger(__name__)

# ── In-memory fallback (local dev only) ───────────────────────────────────────
_local_store: dict[str, str] = {}

# ── Redis client (lazy init) ───────────────────────────────────────────────────
_redis: Optional[aioredis.Redis] = None


async def _get_redis() -> Optional[aioredis.Redis]:
    global _redis
    if _redis is not None:
        return _redis
    try:
        _redis = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=2,
        )
        # await _redis.ping()
        # Inside your async def _get_redis():
        await cast(Awaitable[bool], _redis.ping())
        logger.info("Redis connected ✓")
        return _redis
    except Exception as exc:
        logger.warning("Redis unavailable (%s) — using in-memory store", exc)
        _redis = None
        return None


def _key(conversation_id: int) -> str:
    return f"conv:{conversation_id}"


# ── Public API ─────────────────────────────────────────────────────────────────

async def get_session(conversation_id: int) -> SessionData:
    """Return existing session or a fresh one."""
    k = _key(conversation_id)
    r = await _get_redis()

    raw: Optional[str] = None
    if r:
        raw = await r.get(k)
    else:
        raw = _local_store.get(k)

    if raw:
        return SessionData(**json.loads(raw))

    return SessionData(conversation_id=conversation_id)


async def save_session(session: SessionData) -> None:
    """Persist session to Redis (or in-memory)."""
    k = _key(session.conversation_id)
    raw = session.model_dump_json()
    r = await _get_redis()

    if r:
        await r.setex(k, settings.session_ttl_seconds, raw)
    else:
        _local_store[k] = raw


async def append_turn(
    conversation_id: int,
    role: str,
    content: str,
) -> SessionData:
    """Add a single conversation turn and save."""
    session = await get_session(conversation_id)
    session.history.append(ConversationTurn(role=role, content=content))

    # Keep last 20 turns to avoid huge prompts
    session.history = session.history[-20:]
    await save_session(session)
    return session


async def set_customer_context(
    conversation_id: int,
    ctx: CustomerContext,
) -> None:
    session = await get_session(conversation_id)
    session.customer_context = ctx
    await save_session(session)


async def clear_session(conversation_id: int) -> None:
    k = _key(conversation_id)
    r = await _get_redis()
    if r:
        await r.delete(k)
    else:
        _local_store.pop(k, None)
