from __future__ import annotations

import logging
import traceback
from typing import Any, Dict, List, Optional

import httpx

from backend_3.config import (
    META_API_VERSION,
    META_GRAPH_BASE_URL,
    META_DEFAULT_PHONE_NUMBER_ID,
    META_DEFAULT_ACCESS_TOKEN,
)

logger = logging.getLogger(__name__)

WA_TEXT_LIMIT  = 4096
REQUEST_TIMEOUT = 10.0


class WhatsAppSendError(Exception):
    """Raised when Meta API call fails after handling. Caller decides whether to crash or log."""
    pass


def _build_url(phone_number_id: str) -> str:
    return f"{META_GRAPH_BASE_URL}/{META_API_VERSION}/{phone_number_id}/messages"


async def send_text_message(
    to:              str,
    text:            str,
    phone_number_id: Optional[str] = None,
    access_token:    Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send a single text message via Meta WhatsApp Cloud API.

    Args:
        to:              recipient WhatsApp number (E.164, no '+')
        text:            message body (will be truncated to WA_TEXT_LIMIT)
        phone_number_id: lender's Meta phone_number_id. Falls back to server default.
        access_token:    lender's Meta access token. Falls back to server default.

    Returns:
        Meta API JSON response dict on success.

    Raises:
        WhatsAppSendError: on any failure (timeout, HTTP error, missing creds).
    """
    phone_number_id = phone_number_id or META_DEFAULT_PHONE_NUMBER_ID
    access_token    = access_token or META_DEFAULT_ACCESS_TOKEN

    if not phone_number_id or not access_token:
        logger.error(
            "[WA_SENDER] Missing credentials — phone_number_id=%s access_token_set=%s",
            bool(phone_number_id), bool(access_token),
        )
        raise WhatsAppSendError("Missing phone_number_id or access_token for WhatsApp send")

    if not text:
        text = "..."
    text = text[:WA_TEXT_LIMIT]

    url = _build_url(phone_number_id)
    payload = {
        "messaging_product": "whatsapp",
        "to":                to,
        "type":              "text",
        "text":              {"body": text, "preview_url": False},
    }
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type":  "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        logger.info("[WA_SENDER] sent to=%s len=%d", to, len(text))
        return data

    except httpx.TimeoutException as e:
        logger.error("[WA_SENDER] timeout to=%s\n%s", to, traceback.format_exc())
        raise WhatsAppSendError(f"Meta API timeout sending to {to}") from e

    except httpx.HTTPStatusError as e:
        body = e.response.text if e.response is not None else ""
        logger.error(
            "[WA_SENDER] HTTP %s to=%s body=%s\n%s",
            e.response.status_code if e.response is not None else "?",
            to, body, traceback.format_exc(),
        )
        raise WhatsAppSendError(
            f"Meta API returned HTTP {e.response.status_code if e.response is not None else '?'} for {to}: {body}"
        ) from e

    except Exception as e:
        logger.error("[WA_SENDER] unexpected error to=%s\n%s", to, traceback.format_exc())
        raise WhatsAppSendError(f"Unexpected error sending to {to}: {e}") from e


async def send_text_messages(
    to:              str,
    messages:        List[str],
    phone_number_id: Optional[str] = None,
    access_token:    Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Send multiple sequential text messages (e.g. from response_formatter chunks).
    Stops and raises on first failure — caller decides how to mark wa_send_failed.
    """
    results: List[Dict[str, Any]] = []
    for i, msg in enumerate(messages):
        try:
            result = await send_text_message(
                to=to, text=msg,
                phone_number_id=phone_number_id,
                access_token=access_token,
            )
            results.append(result)
        except WhatsAppSendError:
            logger.error("[WA_SENDER] failed at part %d/%d to=%s", i + 1, len(messages), to)
            raise
    return results

async def validate_whatsapp_credentials(
    phone_number_id: str,
    access_token:    str,
) -> Dict[str, Any]:
    """
    Validates WhatsApp credentials by fetching phone number details from Meta.

    Returns Meta's phone number metadata dict on success (contains
    'display_phone_number', 'verified_name', 'quality_rating', etc).

    Raises:
        WhatsAppSendError: if credentials are invalid or the call fails.
    """
    if not phone_number_id or not access_token:
        raise WhatsAppSendError("phone_number_id and access_token are required for validation")

    url = f"{META_GRAPH_BASE_URL}/{META_API_VERSION}/{phone_number_id}"
    params = {"access_token": access_token}

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        logger.info(
            "[WA_VALIDATE] credentials valid phone_number_id=%s display_number=%s",
            phone_number_id, data.get("display_phone_number"),
        )
        return data

    except httpx.TimeoutException as e:
        logger.error("[WA_VALIDATE] timeout phone_number_id=%s\n%s", phone_number_id, traceback.format_exc())
        raise WhatsAppSendError(f"Meta API timeout validating phone_number_id={phone_number_id}") from e

    except httpx.HTTPStatusError as e:
        body = e.response.text if e.response is not None else ""
        logger.error(
            "[WA_VALIDATE] HTTP %s phone_number_id=%s body=%s",
            e.response.status_code if e.response is not None else "?", phone_number_id, body,
        )
        raise WhatsAppSendError(
            f"Invalid WhatsApp credentials for phone_number_id={phone_number_id}: "
            f"Meta returned HTTP {e.response.status_code if e.response is not None else '?'}. "
            f"Check access_token and phone_number_id."
        ) from e

    except Exception as e:
        logger.error("[WA_VALIDATE] unexpected error phone_number_id=%s\n%s", phone_number_id, traceback.format_exc())
        raise WhatsAppSendError(f"Unexpected error validating phone_number_id={phone_number_id}: {e}") from e