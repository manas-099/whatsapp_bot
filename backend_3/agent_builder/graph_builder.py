from __future__ import annotations

from langchain_core.runnables import RunnableConfig
import asyncio
import logging
import re
import time
import traceback
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, TypedDict

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pathlib import Path
from pydantic import BaseModel, Field, field_validator, ValidationError
import re
from datafog import DataFog
logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 5
MAX_LLM_RETRIES     = 3
LLM_RETRY_DELAY     = 2.0



_datafog = DataFog()

# Indian PII patterns DataFog doesn't cover out of box
_INDIAN_PII_PATTERNS = [
    re.compile(r"\b[2-9]{1}[0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b"),           # Aadhaar
    re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b"),                           # PAN
    re.compile(r"\b[6-9][0-9]{9}\b"),                                       # Indian mobile
    re.compile(r"\b[0-9]{9,18}\b"),                                         # Bank/UPI/account
    re.compile(r"\b(pay|order|refund)_[A-Za-z0-9]{14,}\b", re.IGNORECASE), # Razorpay
    re.compile(r"\b(CF|NACH|NEFT|RTGS|IMPS)[-_]?[A-Z0-9]{8,20}\b", re.IGNORECASE), # NACH/NEFT/CF
    re.compile(r"\b[A-Z]{4}[0-9]{10,16}\b"),                               # Bank NEFT format
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),                               # IFSC
    re.compile(r"\b(TVS|HDBFS|SATIN|HDFC|ICICI|AXIS|SBI)[-/]?[A-Z0-9]{4,20}\b", re.IGNORECASE), # Loan account
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE), # UUID
]
_BLOCKLIST = re.compile(
    r"\b(kill|bomb|hack|exploit|credit.?card.?number|password|ssn)\b",
    re.IGNORECASE,
)
_FALLBACK_BLOCKED = (
    "I'm sorry, I can't help with that. "
    "Please contact support if you need further assistance."
)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — CUSTOM EXCEPTIONS
# ═════════════════════════════════════════════════════════════════════════════

class AgentError(Exception):
    """Base class for all agent errors."""
    pass

class PromptInjectionError(AgentError):
    """Raised when variable injection into a prompt template fails."""
    pass

class LLMFailureError(AgentError):
    """Raised when LLM call fails after all retries."""
    pass

class LLMRateLimitError(LLMFailureError):
    """Raised when LLM API returns rate limit / quota exceeded."""
    pass

class LLMAuthError(LLMFailureError):
    """Raised when LLM API returns auth/key error."""
    pass

class LLMTimeoutError(LLMFailureError):
    """Raised when LLM API call times out."""
    pass

class SupervisorParseError(AgentError):
    """Raised when supervisor structured output fails pydantic validation after all retries."""
    pass

class CRMFetchError(AgentError):
    """Raised when CRM API call fails — stops the run."""
    pass

class ToolExecutionError(AgentError):
    """Raised when a tool call fails — logged, LLM continues without result."""
    pass

class WASenderError(AgentError):
    """Raised when WhatsApp sender fails — logged, marked in state, run not crashed."""
    pass


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — PYDANTIC SCHEMAS
# ═════════════════════════════════════════════════════════════════════════════

class SupervisorOutput(BaseModel):
    intent:     Literal["support", "escalation"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning:  str
    plan:       List[str] = Field(min_length=1)

    @field_validator("plan")
    @classmethod
    def plan_not_empty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("plan must have at least one step")
        return v


class FormatterOutput(BaseModel):
    formatted_messages: List[str]
    char_counts:        List[int]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — AGENT STATE
# ═════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    # Entry
    messages:                   Annotated[Sequence[BaseMessage], add_messages]
    user_id:                    str
    lender_id:                  str
    session_id:                 str
    wa_message_id:              str
    timestamp:                  float

    # Prompt fields
    support_system_prompt:      Optional[str]
    supervisor_system_prompt:   Optional[str]
    current_state_prompt:       Optional[str]
    support_system_variables:   Optional[Dict[str, Any]]

    # Supervisor output
    supervisor:                 Optional[SupervisorOutput]
    route:                      Optional[str]

    # Support tool-call loop
    tool_iterations:            int

    # Memory
    user_profile:               Optional[Dict[str, Any]]
    short_term_ctx:             Optional[Dict[str, Any]]

    # Guardrail / output
    safe:                       bool
    pii_detected:               bool
    blocked_reason:             Optional[str]
    cleaned_response:           Optional[str]
    formatted_output:           Optional[FormatterOutput]

    # Error tracking
    error:                      Optional[str]
    error_type:                 Optional[str]
    wa_send_failed:             bool

    # Final
    final_response:             Optional[str]
    escalate:                   bool


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — TOOLS
# ═════════════════════════════════════════════════════════════════════════════

@tool
async def web_search(query: str) -> str:
    """
    Search the public web for live information.
    Use for product questions, policy lookups, or anything needing current data.
    """
    try:
        _log("TOOL:web_search", f"query={query!r}")
        # TODO: replace with real Tavily / SerpAPI call
        return f"[web result stub for: {query}]"
    except Exception as e:
        logger.error(
            "[TOOL:web_search] failed\nquery=%s\n%s",
            query, traceback.format_exc()
        )
        raise ToolExecutionError(f"web_search failed: {e}") from e


_SUPPORT_TOOLS = [web_search]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — LLM RETRY WRAPPER
# ═════════════════════════════════════════════════════════════════════════════

def _classify_llm_error(e: Exception) -> LLMFailureError:
    """Map raw LLM/HTTP exceptions to typed AgentErrors."""
    msg = str(e).lower()

    if any(k in msg for k in ("rate limit", "quota", "too many requests", "429")):
        return LLMRateLimitError(f"LLM rate limit / quota exceeded: {e}")

    if any(k in msg for k in ("auth", "api key", "unauthorized", "403", "401")):
        return LLMAuthError(f"LLM auth error — check API key: {e}")

    if any(k in msg for k in ("timeout", "timed out", "deadline")):
        return LLMTimeoutError(f"LLM call timed out: {e}")

    return LLMFailureError(f"LLM call failed: {e}")


async def _llm_call_with_retry(
    llm_callable,
    messages:    list,
    node_name:   str,
    max_retries: int = MAX_LLM_RETRIES,
):
    """
    Calls llm_callable.ainvoke(messages) with exponential backoff retry.
    - Auth errors  → no retry, fails immediately
    - Other errors → retries up to max_retries with exponential backoff
    - Raises LLMFailureError after all retries exhausted
    """
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            _log(node_name, f"LLM call attempt {attempt}/{max_retries}")
            return await llm_callable.ainvoke(messages)

        except Exception as e:
            typed_error = _classify_llm_error(e)
            last_error  = typed_error

            logger.error(
                "[%s] LLM attempt %d/%d failed — %s: %s\n%s",
                node_name, attempt, max_retries,
                type(typed_error).__name__, typed_error,
                traceback.format_exc(),
            )
            _log(node_name, f"attempt {attempt} failed — {type(typed_error).__name__}")

            if isinstance(typed_error, LLMAuthError):
                _log(node_name, "Auth error — aborting retries immediately")
                break

            if attempt < max_retries:
                delay = LLM_RETRY_DELAY * attempt
                _log(node_name, f"Retrying in {delay}s...")
                await asyncio.sleep(delay)

    raise LLMFailureError(
        f"LLM failed after {max_retries} attempts in [{node_name}]. "
        f"Last error: {last_error}"
    )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — PROMPT INJECTION HELPER
# ═════════════════════════════════════════════════════════════════════════════

def _inject_variables(template: str, variables: Dict[str, Any], prompt_name: str) -> str:
    """
    Safely inject variables into prompt template using {key} placeholders.
    - Empty/None template   → returns empty string, logs warning
    - Empty/None variables  → returns template as-is
    - Missing key           → leaves {key} as-is, logs warning
    - Malformed placeholder → raises PromptInjectionError
    - Positional {0} style  → raises PromptInjectionError
    - Unexpected error      → raises PromptInjectionError
    """
    if not template:
        logger.warning("[PROMPT_INJECT] %s is empty/None — returning empty string", prompt_name)
        _log("PROMPT_INJECT", f"WARNING: {prompt_name} is empty/None")
        return ""

    if not variables:
        return template

    class SafeDict(dict):
        def __missing__(self, key: str) -> str:
            logger.warning(
                "[PROMPT_INJECT] variable '%s' not found for %s — left as-is",
                key, prompt_name
            )
            _log("PROMPT_INJECT", f"WARNING: '{key}' missing in {prompt_name} — left as-is")
            return f"{{{key}}}"

    try:
        return template.format_map(SafeDict(variables))

    except ValueError as e:
        logger.error(
            "[PROMPT_INJECT] Malformed placeholder in %s: %s\n%s",
            prompt_name, e, traceback.format_exc()
        )
        raise PromptInjectionError(
            f"Malformed placeholder in {prompt_name} — check {{key}} syntax: {e}"
        )
    except IndexError as e:
        logger.error(
            "[PROMPT_INJECT] Positional placeholder in %s: %s\n%s",
            prompt_name, e, traceback.format_exc()
        )
        raise PromptInjectionError(
            f"Positional {{0}} style not supported in {prompt_name}: {e}"
        )
    except Exception as e:
        logger.error(
            "[PROMPT_INJECT] Unexpected error in %s: %s\n%s",
            prompt_name, e, traceback.format_exc()
        )
        raise PromptInjectionError(
            f"Unexpected error injecting variables into {prompt_name}: {e}"
        )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — CONTEXT INJECTOR NODE
# ═════════════════════════════════════════════════════════════════════════════

CRM_API_URL = "https://your-crm.example.com/api/v1/customers"
CRM_API_KEY = "your-api-key-here"


async def context_injector_node(state: AgentState) -> Dict[str, Any]:
    """
    Calls CRM API for current user_id.
    On ANY failure → raises CRMFetchError → routes to error_node.
    Currently commented out for development — returns state as-is.
    """
    user_id = state["user_id"]

    # ── Uncomment when CRM is ready ───────────────────────────────────────────
    # try:
    #     async with httpx.AsyncClient(timeout=5.0) as client:
    #         resp = await client.get(
    #             f"{CRM_API_URL}/{user_id}",
    #             headers={"Authorization": f"Bearer {CRM_API_KEY}"},
    #         )
    #         resp.raise_for_status()
    #         crm_data: Dict[str, Any] = resp.json()
    #     existing_profile: Dict[str, Any] = state.get("user_profile") or {}
    #     merged_profile = {**existing_profile, **crm_data}
    #     _log("CONTEXT_INJECTOR", f"user={user_id} profile_keys={list(merged_profile.keys())}")
    #     return {"user_profile": merged_profile}
    # except httpx.TimeoutException as e:
    #     logger.error("[CONTEXT_INJECTOR] CRM timeout user=%s\n%s", user_id, traceback.format_exc())
    #     raise CRMFetchError(f"CRM timed out for user={user_id}") from e
    # except httpx.HTTPStatusError as e:
    #     logger.error("[CONTEXT_INJECTOR] CRM HTTP %s user=%s\n%s", e.response.status_code, user_id, traceback.format_exc())
    #     raise CRMFetchError(f"CRM returned HTTP {e.response.status_code} for user={user_id}") from e
    # except Exception as e:
    #     logger.error("[CONTEXT_INJECTOR] Unexpected CRM error user=%s\n%s", user_id, traceback.format_exc())
    #     raise CRMFetchError(f"Unexpected CRM error for user={user_id}: {e}") from e

    _log("CONTEXT_INJECTOR", f"user={user_id} (CRM stub — returning state as-is)")
    return {}


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — SUPERVISOR NODE
# ═════════════════════════════════════════════════════════════════════════════

_SUPERVISOR_SYSTEM_FALLBACK = (
    "You are a supervisor that classifies customer WhatsApp messages.\n"
    "Intents:\n"
    "  support    – FAQs, account questions, order enquiries, general help\n"
    "  escalation – abusive language, legal threats, explicit request for human agent\n\n"
    "Return JSON: intent, confidence (0-1), reasoning, plan (ordered steps for support agent)."
)


async def supervisor_node(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
    """
    LLM #1 — structured output call.
    Reads supervisor_llm from registry via thread_id in config.
    Retries up to MAX_LLM_RETRIES.
    On failure        → raises LLMFailureError  → error_node.
    On parse failure  → raises SupervisorParseError → error_node.
    """
    from backend_3.registry.factory import get_registry
    from backend_3.registry.llm_loader import get_llm_instances

    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        raise LLMFailureError("thread_id missing from config — cannot fetch LLM from registry")

    try:
        registry       = get_registry()
        instances      = await get_llm_instances(thread_id, registry)
        supervisor_llm = instances["supervisor_llm"]
    except LLMFailureError:
        raise
    except Exception as e:
        logger.error("[SUPERVISOR] registry fetch failed: %s\n%s", e, traceback.format_exc())
        raise LLMFailureError(f"Failed to fetch supervisor_llm from registry: {e}") from e

    system_prompt = state.get("supervisor_system_prompt") or _SUPERVISOR_SYSTEM_FALLBACK
    last_msg      = _last_human(state)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=(
            f"User message: {last_msg}\n"
            f"User profile: {state.get('user_profile', {})}\n"
            f"Session context: {state.get('short_term_ctx', {})}"
        )),
    ]

    try:
        result: SupervisorOutput = await _llm_call_with_retry(
            supervisor_llm, messages, node_name="SUPERVISOR"
        )
    except LLMFailureError:
        raise

    try:
        if not isinstance(result, SupervisorOutput):
            result = SupervisorOutput.model_validate(result)
    except (ValidationError, Exception) as e:
        logger.error(
            "[SUPERVISOR] Pydantic parse failed: %s\n%s",
            e, traceback.format_exc()
        )
        raise SupervisorParseError(f"Supervisor output parse failed: {e}") from e

    _log("SUPERVISOR", f"intent={result.intent} conf={result.confidence:.2f} plan={result.plan}")
    return {
        "messages":   [AIMessage(content=f"[Supervisor] {result.intent} | {' → '.join(result.plan)}", name="supervisor")],
        "supervisor": result,
        "route":      result.intent,
    }


def route_after_supervisor(state: AgentState) -> Literal["support_agent", "escalation_agent"]:
    return "escalation_agent" if state.get("route") == "escalation" else "support_agent"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — ESCALATION AGENT
# ═════════════════════════════════════════════════════════════════════════════

async def escalation_agent(state: AgentState) -> Dict[str, Any]:
    """Pure Python. No LLM. Canned escalation message."""
    _log("ESCALATION", f"user={state['user_id']} → human callback queued")
    return {
        "escalate":         True,
        "cleaned_response": (
            "Thank you for reaching out. A member of our team will call you back shortly. "
            "Please keep your phone nearby."
        ),
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10 — SUPPORT AGENT NODE
# ═════════════════════════════════════════════════════════════════════════════

_SUPPORT_SYSTEM_FALLBACK = (
    "You are a helpful WhatsApp customer support agent.\n"
    "Keep replies concise and friendly.\n\n"
    "Execution plan:\n{plan}"
)


async def support_agent_node(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
    """
    LLM #2 — bound to tools, re-entered after each tool result.
    Reads support_llm from registry via thread_id in config.
    Injects variables into support_system_prompt + current_state_prompt.
    Retries up to MAX_LLM_RETRIES on failure.
    """
    from backend_3.registry.factory import get_registry
    from backend_3.registry.llm_loader import get_llm_instances

    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        raise LLMFailureError("thread_id missing from config — cannot fetch LLM from registry")

    try:
        registry    = get_registry()
        instances   = await get_llm_instances(thread_id, registry)
        support_llm = instances["support_llm"]
    except LLMFailureError:
        raise
    except Exception as e:
        logger.error("[SUPPORT_AGENT] registry fetch failed: %s\n%s", e, traceback.format_exc())
        raise LLMFailureError(f"Failed to fetch support_llm from registry: {e}") from e

    supervisor          = state.get("supervisor")
    plan_text           = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(supervisor.plan if supervisor else []))
    variables           = state.get("support_system_variables") or {}
    variables_with_plan = {**variables, "plan": plan_text}

    support_sys  = state.get("support_system_prompt") or _SUPPORT_SYSTEM_FALLBACK
    state_prompt = state.get("current_state_prompt") or ""

    try:
        support_sys  = _inject_variables(support_sys, variables_with_plan, "support_system_prompt")
        state_prompt = _inject_variables(state_prompt, variables, "current_state_prompt")
    except PromptInjectionError as e:
        logger.error("[SUPPORT_AGENT] Prompt injection failed: %s\n%s", e, traceback.format_exc())
        raise

    full_system = (
        f"{support_sys}\n\n## Current State Instructions\n{state_prompt}"
        if state_prompt else support_sys
    )

    messages = [SystemMessage(content=full_system)] + list(state["messages"])

    _log("SUPPORT_AGENT", f"iter={state.get('tool_iterations', 0)} invoking LLM")

    try:
        response: AIMessage = await _llm_call_with_retry(
            support_llm, messages, node_name="SUPPORT_AGENT"
        )
    except LLMFailureError:
        raise

    return {
        "messages":        [response],
        "tool_iterations": state.get("tool_iterations", 0) + 1,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11 — GUARDRAILS
# ═════════════════════════════════════════════════════════════════════════════

async def guardrails_node(state: AgentState) -> Dict[str, Any]:
    """Pure Python safety layer — no LLM."""
    if state.get("escalate") and state.get("cleaned_response"):
        candidate = state["cleaned_response"]
    else:
        last_ai   = _last_ai_message(state)
        candidate = _ai_text(last_ai) if last_ai else ""

    if not candidate or not candidate.strip():
        logger.warning("[GUARDRAILS] candidate is empty — using fallback")
        _log("GUARDRAILS", "WARNING: empty candidate — using fallback")
        return {
            "safe":             True,
            "pii_detected":     False,
            "blocked_reason":   None,
            "cleaned_response": "I'm unable to process your request right now. Please try again.",
        }

    if _BLOCKLIST.search(candidate):
        logger.warning("[GUARDRAILS] blocklist hit")
        _log("GUARDRAILS", "BLOCKED — blocklist hit")
        return {
            "safe":             False,
            "pii_detected":     False,
            "blocked_reason":   "blocklist",
            "cleaned_response": _FALLBACK_BLOCKED,
        }
    pii_found = False
    cleaned   = candidate

    # DataFog handles email, phone, credit card
    try:
        datafog_result = _datafog.sanitize(cleaned, engine="regex")
        if datafog_result != cleaned:
            pii_found = True
            cleaned   = datafog_result
    except Exception as e:
        logger.warning("[GUARDRAILS] DataFog failed, falling back to regex: %s", e)

    # Indian PII patterns
    for pattern in _INDIAN_PII_PATTERNS:
        if pattern.search(cleaned):
            pii_found = True
            cleaned   = pattern.sub("[REDACTED]", cleaned)

    _log("GUARDRAILS", f"safe=True pii={pii_found}")
    return {
        "safe":             True,
        "pii_detected":     pii_found,
        "blocked_reason":   None,
        "cleaned_response": cleaned,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 12 — CENTRAL ERROR NODE
# ═════════════════════════════════════════════════════════════════════════════

_ERROR_MESSAGES: Dict[str, str] = {
    "CRMFetchError":        "We're unable to fetch your account details right now due to a technical issue. Please try again shortly.",
    "LLMFailureError":      "We're experiencing a technical issue processing your request. Please try again in a moment.",
    "LLMRateLimitError":    "Our system is currently busy. Please try again in a few minutes.",
    "LLMAuthError":         "We're experiencing a technical issue. Please contact support if this persists.",
    "LLMTimeoutError":      "Our system took too long to respond. Please try again.",
    "SupervisorParseError": "We encountered an issue understanding your request. Please try again.",
    "PromptInjectionError": "We encountered a configuration issue. Please contact support.",
    "default":              "Something went wrong on our end. Please try again or contact support.",
}


async def error_node(state: AgentState) -> Dict[str, Any]:
    """
    Central error handler.
    Reads error_type from state → picks user-facing message.
    Always routes to response_formatter → wa_sender so user gets a message.
    """
    error_type   = state.get("error_type") or "default"
    error_msg    = state.get("error") or "Unknown error"
    user_message = _ERROR_MESSAGES.get(error_type, _ERROR_MESSAGES["default"])

    logger.error(
        "[ERROR_NODE] error_type=%s error=%s user=%s lender=%s session=%s",
        error_type, error_msg,
        state.get("user_id"), state.get("lender_id"), state.get("session_id"),
    )
    _log("ERROR_NODE", f"user={state.get('user_id')} lender={state.get('lender_id', 'n/a')} session={state['session_id']} error_type={error_type} → sending user-facing message")

    return {
        "safe":             True,
        "cleaned_response": user_message,
        "final_response":   user_message,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 13 — FORMATTER + WA SENDER
# ═════════════════════════════════════════════════════════════════════════════

async def response_formatter_node(state: AgentState) -> Dict[str, Any]:
    """Split cleaned response into ≤4096-char WhatsApp messages."""
    raw      = state.get("cleaned_response") or "Something went wrong."
    WA_LIMIT = 4096
    parts    = [raw[i: i + WA_LIMIT] for i in range(0, len(raw), WA_LIMIT)]
    fmt      = FormatterOutput(formatted_messages=parts, char_counts=[len(p) for p in parts])
    _log("FORMATTER", f"parts={len(parts)} chars={fmt.char_counts}")
    return {"formatted_output": fmt, "final_response": parts[0]}


async def wa_sender_node(state: AgentState) -> Dict[str, Any]:
    """
    POST formatted reply to WhatsApp via Meta API (stubbed).
    On failure → logs, marks wa_send_failed=True, does NOT crash run.
    """
    fmt      = state.get("formatted_output")
    messages = fmt.formatted_messages if fmt else [state.get("final_response", "")]
    user_id  = state["user_id"]
    msg_id   = state.get("wa_message_id", "")

    try:
        for i, msg in enumerate(messages):
            # TODO: replace with real Meta /v1/messages POST
            _log("WA_SENDER", f"→ user={user_id} msg_id={msg_id} part={i+1}/{len(messages)} len={len(msg)}")
        _trace_span(state)
        return {"final_response": messages[0], "wa_send_failed": False}

    except Exception as e:
        logger.error(
            "[WA_SENDER] Failed to send user=%s msg_id=%s: %s\n%s",
            user_id, msg_id, e, traceback.format_exc()
        )
        _log("WA_SENDER", f"ERROR: failed to send — {e} — marking wa_send_failed=True")
        return {
            "final_response": messages[0] if messages else "",
            "wa_send_failed": True,
        }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 14 — OBSERVABILITY HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _log(node: str, msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}][{node:24s}] {msg}")


def _trace_span(state: AgentState) -> None:
    elapsed = round(time.time() - state.get("timestamp", time.time()), 3)
    sv      = state.get("supervisor")
    _log("TRACE", (
        f"user={state['user_id']} lender={state.get('lender_id', 'n/a')} session={state['session_id']} "
        f"intent={sv.intent if sv else 'n/a'} "
        f"tool_iters={state.get('tool_iterations', 0)} "
        f"elapsed_s={elapsed}"
    ))


def _last_human(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


def _last_ai_message(state: AgentState) -> Optional[AIMessage]:
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage):
            return msg
    return None


def _ai_text(msg: AIMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    parts = [b.get("text", "") for b in msg.content if isinstance(b, dict) and b.get("type") == "text"]
    return " ".join(parts)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 15 — GRAPH ASSEMBLY
# ═════════════════════════════════════════════════════════════════════════════

def build_graph(
    support_system_prompt:    str,
    supervisor_system_prompt: str,
    save_graph_image:         bool = True,
):
    """
    Builds and compiles the LangGraph agent.

    Args:
        support_system_prompt:    Static system prompt for support LLM.
                                  Supports {plan} + any {variable} placeholders.
        supervisor_system_prompt: Static system prompt for supervisor LLM.
        save_graph_image:         Save graph PNG to /resources/agent_graph.png

    LLMs are NOT passed here — they are loaded at conversation start
    via POST /conversation/start and fetched from registry per thread_id.

    Runtime state fields expected per invocation:
        current_state_prompt      (str)            — active state prompt from UI
        support_system_variables  (Dict[str, Any]) — variables injected into prompts
    """

    async def entry_node(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
        """
        Hydrates session context.
        Validates LLM registry has entries for this thread_id.
        Injects static prompts into state.
        """
        from backend_3.registry.factory import get_registry
        from backend_3.registry.llm_loader import get_llm_instances

        thread_id = config.get("configurable", {}).get("thread_id")

        # Validate registry has this thread — early fail before any LLM call
        if thread_id:
            try:
                registry  = get_registry()
                instances = await get_llm_instances(thread_id, registry)
                _log("ENTRY", f"registry validated ✓ thread={thread_id} keys={list(instances.keys())}")
            except LLMFailureError as e:
                logger.error("[ENTRY] registry validation failed: %s", e)
                raise
        else:
            logger.warning("[ENTRY] no thread_id in config — skipping registry validation")

        short_term_ctx = {"session_id": state["session_id"], "turn_count": 1}
        user_profile   = {"user_id": state["user_id"], "name": "Customer", "tier": "standard"}

        _log("ENTRY", f"user={state['user_id']} lender={state.get('lender_id', 'n/a')}  session={state['session_id']} hydrated")
        return {
            "timestamp":                time.time(),
            "short_term_ctx":           short_term_ctx,
            "user_profile":             user_profile,
            "tool_iterations":          0,
            "escalate":                 False,
            "safe":                     True,
            "pii_detected":             False,
            "blocked_reason":           None,
            "cleaned_response":         None,
            "error":                    None,
            "error_type":               None,
            "wa_send_failed":           False,
            "support_system_prompt":    support_system_prompt,
            "supervisor_system_prompt": supervisor_system_prompt,
        }

    # ── Graph ─────────────────────────────────────────────────────────────────
    wf         = StateGraph(AgentState)
    _tool_node = ToolNode(_SUPPORT_TOOLS)

    # Nodes
    wf.add_node("entry",              entry_node)
    wf.add_node("context_injector",   context_injector_node)
    wf.add_node("supervisor",         supervisor_node)
    wf.add_node("support_agent",      support_agent_node)
    wf.add_node("tools",              _tool_node)
    wf.add_node("escalation_agent",   escalation_agent)
    wf.add_node("guardrails",         guardrails_node)
    wf.add_node("error_node",         error_node)
    wf.add_node("response_formatter", response_formatter_node)
    wf.add_node("wa_sender",          wa_sender_node)

    # Edges
    wf.set_entry_point("entry")
    wf.add_edge("entry",            "context_injector")
    wf.add_edge("context_injector", "supervisor")

    wf.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"support_agent": "support_agent", "escalation_agent": "escalation_agent"},
    )

    wf.add_edge("escalation_agent", "guardrails")

    wf.add_conditional_edges(
        "support_agent",
        tools_condition,
        {"tools": "tools", END: "guardrails"},
    )
    wf.add_edge("tools",              "support_agent")

    # Happy path
    wf.add_edge("guardrails",         "response_formatter")
    wf.add_edge("response_formatter", "wa_sender")
    wf.add_edge("wa_sender",          END)

    # Error path — always reaches user
    wf.add_edge("error_node",         "response_formatter")

    # Memory
    from backend_3.config import REDIS_URL, ENV

    if ENV == "production":
        from langgraph.checkpoint.redis import RedisSaver
        checkpointer = RedisSaver.from_conn_string(REDIS_URL)
    else:
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()
    compiled_agent = wf.compile(checkpointer=checkpointer)

    # Save graph image
    if save_graph_image:
        try:
            resources_dir = Path(__file__).parent.parent / "resources"
            resources_dir.mkdir(parents=True, exist_ok=True)
            image_path    = resources_dir / "agent_graph.png"
            png_bytes     = compiled_agent.get_graph().draw_mermaid_png()
            image_path.write_bytes(png_bytes)
            logger.info("Agent graph saved → %s", image_path)
            print(f"[build_graph] Agent graph saved → {image_path}")
        except Exception as exc:
            logger.warning("Could not save graph image: %s", exc)
            print(f"[build_graph] Warning: graph image not saved ({exc})")

    logger.info("Agent built successfully ✓")
    return compiled_agent, checkpointer