"""
Intent Router.

Takes the LLMIntent and executes the correct action:
  send_reply      → POST message to Chatwoot
  payment_link    → fetch/refresh link from CRM, then send it
  human_handoff   → set conv status → open in Chatwoot
  schedule_callback → store flag in session, confirm to customer
"""
from __future__ import annotations

import logging


from utils.schemas import LLMIntent, SessionData
from utils.chatwoot_client import chatwoot
from utils.crm import crm
from utils.session_store import store

logger = logging.getLogger(__name__)


async def route(
    intent: LLMIntent,
    session: SessionData,
    conversation_id: int,
) -> None:
    """Dispatch intent → correct action(s)."""

    action = intent.action.lower().strip()
    logger.info("Conv %s | action=%s", conversation_id, action)

    # ── 1. Send reply (always send the reply_text regardless of action) ────────
    if intent.reply_text:
        await chatwoot.send_message(conversation_id, intent.reply_text)

    # ── 2. Payment link ────────────────────────────────────────────────────────
    if action == "payment_link":
        link = intent.payment_link  # LLM may have included it from CRM context

        # If not in intent, refresh from CRM
        if not link and session.customer_context and session.customer_context.customer_id:
            link = await crm.trigger_payment_link(session.customer_context.customer_id)

        if link:
            await chatwoot.send_message(
                conversation_id,
                f"Here is your secure payment link 👇\n{link}",
            )
            # Add private note for agent visibility
            await chatwoot.add_private_note(
                conversation_id,
                f"[BOT] Payment link sent to customer. Link: {link}",
            )
        else:
            logger.warning("Conv %s: payment link unavailable", conversation_id)
            await chatwoot.send_message(
                conversation_id,
                "I'm sorry, I couldn't generate your payment link right now. "
                "Please try again in a few minutes or call our helpline.",
            )

    # ── 3. Human handoff ───────────────────────────────────────────────────────
    elif action == "human_handoff":
        await chatwoot.handoff_to_human(conversation_id)
        await chatwoot.add_private_note(
            conversation_id,
            f"[BOT] Escalated to human agent. Reason: {intent.reason or 'Customer requested'}",
        )
        logger.info("Conv %s handed off to human agent", conversation_id)

    # ── 4. Schedule callback ───────────────────────────────────────────────────
    elif action == "schedule_callback":
        session.callback_scheduled = True
        session.last_intent = "schedule_callback"
        await store.save_session(session)

        cb_time = intent.callback_time or "+1hr"
        await chatwoot.add_private_note(
            conversation_id,
            f"[BOT] Callback scheduled: {cb_time}. "
            f"Reason: {intent.reason or 'Customer requested callback'}",
        )
        logger.info("Conv %s: callback scheduled at %s", conversation_id, cb_time)

    # ── 5. Default: send_reply (already sent above) ───────────────────────────
    else:
        pass  # reply_text already sent

    # ── Update last intent in session ─────────────────────────────────────────
    session.last_intent = action
    await store.save_session(session)
