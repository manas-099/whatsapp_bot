"""
CredResolve CRM service.

Fetches customer data by phone number.
Returns a CustomerContext object (or a "not found" one).

NOTE: Adjust the endpoint paths / response field names once you get
the actual CredResolve API docs.
"""
from __future__ import annotations

import logging
from typing import Optional

import httpx

# from app.config import settings
# from app.models import CustomerContext
from utils.config_loader import settings
from utils.schemas import CustomerContext
logger = logging.getLogger(__name__)

_HEADERS = {
    "Authorization": f"Bearer {settings.credresolve_api_key}",
    "Content-Type": "application/json",
    "Accept": "application/json",
}

TIMEOUT = httpx.Timeout(10.0)


def _normalise_phone(phone: str) -> str:
    """Strip spaces, dashes, leading +."""
    return phone.replace(" ", "").replace("-", "").lstrip("+")


async def get_customer_by_phone(phone: str) -> CustomerContext:
    """
    Hit CredResolve /customers?phone={phone} and map the response.
    Falls back to CustomerContext(found=False) on any error.
    """
    normalised = _normalise_phone(phone)
    url = f"{settings.credresolve_base_url}/customers"

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.get(
                url,
                headers=_HEADERS,
                params={"phone": normalised},
            )
            resp.raise_for_status()
            data: dict = resp.json()

    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            logger.info("CRM: customer not found for %s", normalised)
            return CustomerContext(found=False, phone=phone)
        logger.error("CRM HTTP error %s: %s", exc.response.status_code, exc)
        return CustomerContext(found=False, phone=phone)

    except Exception as exc:
        logger.error("CRM request failed: %s", exc)
        return CustomerContext(found=False, phone=phone)

    # ── Map CRM response fields → CustomerContext ──────────────────────────
    # Adjust keys to match actual CredResolve response shape
    customer = data.get("customer") or data  # handle both wrapped and flat

    return CustomerContext(
        found=True,
        customer_id=str(customer.get("id", "")),
        name=customer.get("name") or customer.get("full_name"),
        phone=phone,
        emi_amount=_safe_float(customer.get("emi_amount")),
        outstanding_balance=_safe_float(customer.get("outstanding_balance") or customer.get("outstanding")),
        due_date=customer.get("due_date") or customer.get("next_due_date"),
        ptp_url=customer.get("ptp_url") or customer.get("payment_link"),
        loan_account=customer.get("loan_account") or customer.get("account_number"),
        overdue_days=_safe_int(customer.get("overdue_days") or customer.get("dpd")),
    )


async def trigger_payment_link(customer_id: str) -> Optional[str]:
    """
    Ask CredResolve to generate / refresh a payment link for the customer.
    Returns the URL or None on failure.
    """
    url = f"{settings.credresolve_base_url}/customers/{customer_id}/payment-link"
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(url, headers=_HEADERS)
            resp.raise_for_status()
            data = resp.json()
            return data.get("payment_url") or data.get("ptp_url")
    except Exception as exc:
        logger.error("CRM payment link error for %s: %s", customer_id, exc)
        return None


# ── helpers ────────────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> Optional[int]:
    try:
        return int(val) if val is not None else None
    except (TypeError, ValueError):
        return None
