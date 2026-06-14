from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend_3.api.conversation import router as conversation_router
from backend_3.api.webhook import router as webhook_router
from backend_3.registry.factory import get_registry
from backend_3.registry.llm_loader import SUPPORTED_PROVIDERS
from backend_3.agent_builder.graph_builder import build_graph
from backend_3.agent_builder.prompts import SUPPORT_SYSTEM_PROMPT, SUPERVISOR_SYSTEM_PROMPT
from backend_3.config import REGISTRY_BACKEND

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


import re


_LOG_PII_PATTERNS = [
    re.compile(r"\b[2-9]{1}[0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b"),           # Aadhaar
    re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b"),                           # PAN
    re.compile(r"\b[6-9][0-9]{9}\b"),                                       # Indian mobile
    re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,}"),          # Email
    re.compile(r"\b[0-9]{9,18}\b"),                                         # Bank/UPI/account
    re.compile(r"\b(pay|order|refund)_[A-Za-z0-9]{14,}\b", re.IGNORECASE), # Razorpay
    re.compile(r"\b(CF|NACH|NEFT|RTGS|IMPS)[-_]?[A-Z0-9]{8,20}\b", re.IGNORECASE), # NACH/NEFT/CF
    re.compile(r"\b[A-Z]{4}[0-9]{10,16}\b"),                               # Bank NEFT format
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),                               # IFSC
    re.compile(r"\b(TVS|HDBFS|SATIN|HDFC|ICICI|AXIS|SBI)[-/]?[A-Z0-9]{4,20}\b", re.IGNORECASE), # Loan account
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE), # UUID
]

class PIILogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            for pattern in _LOG_PII_PATTERNS:
                msg = pattern.sub("[REDACTED]", msg)
            record.msg  = msg
            record.args = ()
        except Exception:
            pass
        return True
# ═════════════════════════════════════════════════════════════════════════════
# LIFESPAN — replaces deprecated @app.on_event("startup/shutdown")
# ═════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs at startup (before yield) and shutdown (after yield).
    Replaces @app.on_event which is deprecated in newer FastAPI versions.
    """
    # ── STARTUP ───────────────────────────────────────────────────────────────

    # 1. Init registry
    registry = get_registry()
    logger.info("[startup] Registry backend: %s", REGISTRY_BACKEND)
    # Attach PII filter to root logger — protects ALL log lines
    pii_filter = PIILogFilter()
    for handler in logging.root.handlers:
        handler.addFilter(pii_filter)
    logger.info("[startup] PII log filter attached ✓")

    # 2. Build agent graph once — stored on app.state, reused for all requests
    try:
        agent, checkpointer = build_graph(
            support_system_prompt    = SUPPORT_SYSTEM_PROMPT,
            supervisor_system_prompt = SUPERVISOR_SYSTEM_PROMPT,
            save_graph_image         = True,
        )
        app.state.agent        = agent
        app.state.checkpointer = checkpointer
        logger.info("[startup] Agent graph built and stored on app.state ✓")

    except Exception as e:
        logger.error("[startup] CRITICAL — failed to build agent graph: %s", e)
        raise   # fail fast — do not start server with broken agent

    logger.info("[startup] Server ready ✓")

    yield   # ← server is running, handling requests

    # ── SHUTDOWN ──────────────────────────────────────────────────────────────

    # Close Redis connection if applicable
    if hasattr(registry, "close"):
        await registry.close()
        logger.info("[shutdown] Registry connection closed")

    logger.info("[shutdown] Server shut down cleanly ✓")


# ═════════════════════════════════════════════════════════════════════════════
# APP
# ═════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title       = "WhatsApp Agent API",
    description = "Agentic WhatsApp support bot with pluggable LLM backends",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.include_router(conversation_router)
app.include_router(webhook_router)


# ═════════════════════════════════════════════════════════════════════════════
# UTILITY ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    """Health check — confirms server is up and agent is ready."""
    return {
        "status":           "ok",
        "registry_backend": REGISTRY_BACKEND,
        "agent_ready":      hasattr(app.state, "agent"),
    }


@app.get("/providers")
async def list_providers():
    """Returns list of supported LLM providers for UI dropdown."""
    return {"supported_providers": sorted(SUPPORTED_PROVIDERS)}