from __future__ import annotations

import time
import json
import asyncio
import ast
import logging
import os

from langchain_core.messages import HumanMessage, AIMessage
from backend_3.agent_builder.graph_builder import build_graph
from backend_3.agent_builder.prompts import SUPPORT_SYSTEM_PROMPT, SUPERVISOR_SYSTEM_PROMPT
from backend_3.registry.factory import get_registry
from backend_3.registry.llm_loader import load_and_register_llms

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich.table import Table
from rich import box
from datetime import datetime

# ── Suppress LangGraph msgpack deserialization warnings ───────────────────────
os.environ.setdefault(
    "LANGGRAPH_ALLOWED_MSGPACK_MODULES",
    "backend_2.agent_builder.new_graph_builder",
)

# ── Logging ───────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)

console = Console()

# ── Test config ───────────────────────────────────────────────────────────────
TEST_THREAD_ID = "thread_test_001"
TEST_USER_ID   = "test_user"
TEST_LENDER_ID = "HDBFS"

# Dual LLM config — both supervisor + support
TEST_SUPERVISOR_PROVIDER = "gemini"
TEST_SUPPORT_PROVIDER    = "gemini"

# ── Build agent graph once at module level — reused for all turns ─────────────
agent, checkpointer = build_graph(
    support_system_prompt    = SUPPORT_SYSTEM_PROMPT,
    supervisor_system_prompt = SUPERVISOR_SYSTEM_PROMPT,
    save_graph_image         = True,
)
logger.info("[test] Agent graph built ✓")


# ═════════════════════════════════════════════════════════════════════════════
# SETUP — register LLMs once before chat loop
# ═════════════════════════════════════════════════════════════════════════════

async def setup() -> None:
    """
    Runs once before chat loop starts.
    Registers provider metadata (lender_id + dual LLM config) and loads
    LLM instances into registry under TEST_THREAD_ID.
    In production this is handled by POST /conversation/start.
    """
    try:
        registry = get_registry()

        await registry.set_provider(
            thread_id             = TEST_THREAD_ID,
            user_id               = TEST_USER_ID,
            lender_id             = TEST_LENDER_ID,
            supervisor_provider   = TEST_SUPERVISOR_PROVIDER,
            support_provider      = TEST_SUPPORT_PROVIDER,
            supervisor_api_key    = None,   # falls back to env
            supervisor_model_name = None,   # falls back to config.yaml
            support_api_key       = None,
            support_model_name    = None,
            whatsapp_phone_number_id = None,
            whatsapp_access_token    = None,
            whatsapp_verify_token    = None,
        )

        await load_and_register_llms(
            thread_id             = TEST_THREAD_ID,
            registry              = registry,
            supervisor_provider   = TEST_SUPERVISOR_PROVIDER,
            supervisor_api_key    = None,
            supervisor_model_name = None,
            support_provider      = TEST_SUPPORT_PROVIDER,
            support_api_key       = None,
            support_model_name    = None,
        )

        logger.info(
            "[setup] LLMs registered thread=%s lender=%s supervisor=%s support=%s ✓",
            TEST_THREAD_ID, TEST_LENDER_ID, TEST_SUPERVISOR_PROVIDER, TEST_SUPPORT_PROVIDER,
        )
        print(
            f"[setup] LLMs registered for thread={TEST_THREAD_ID} "
            f"lender={TEST_LENDER_ID} supervisor={TEST_SUPERVISOR_PROVIDER} "
            f"support={TEST_SUPPORT_PROVIDER} ✓"
        )

    except Exception as e:
        logger.error("[setup] Failed to register LLMs: %s", e)
        raise


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _now() -> str:
    return datetime.now().strftime("%I:%M %p")


def print_user_bubble(text: str) -> None:
    ts      = _now()
    content = Text()
    content.append(f"{text}\n", style="bold white")
    content.append(f"  {ts} ✓✓", style="dim green")
    console.print(
        Panel(
            content,
            title       = "[bold green]You[/bold green]",
            title_align = "right",
            border_style= "green",
            padding     = (0, 2),
            expand      = False,
        ),
        justify="right",
    )


def print_agent_bubble(text: str) -> None:
    ts      = _now()
    content = Text()
    content.append(f"{text}\n", style="white")
    content.append(f"  {ts}", style="dim white")
    console.print(
        Panel(
            content,
            title       = "[bold cyan]🤖 Priya[/bold cyan]",
            title_align = "left",
            border_style= "cyan",
            padding     = (0, 2),
            expand      = False,
        ),
        justify="left",
    )


def print_stream_event(event: dict) -> None:
    for node_name, node_output in event.items():
        if node_name == "__end__":
            continue

        console.print(
            f"  [dim]⟶  node [bold yellow]{node_name}[/bold yellow] fired[/dim]"
        )

        if not isinstance(node_output, dict):
            continue

        if "route" in node_output and node_output["route"]:
            console.print(
                f"     [dim]↪  route → [bold magenta]{node_output['route']}[/bold magenta][/dim]"
            )

        for msg in node_output.get("messages", []):
            if isinstance(msg, AIMessage):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        console.print(
                            f"     [dim]🔧 tool call → [bold blue]{tc.get('name', tc)}[/bold blue][/dim]"
                        )
                raw = msg.content
                if raw:
                    preview = str(raw)[:120].replace("\n", " ")
                    console.print(
                        f"     [dim]💬 ai → [italic]{preview}{'…' if len(str(raw)) > 120 else ''}[/italic][/dim]"
                    )
            elif hasattr(msg, "name") and hasattr(msg, "content"):
                preview = str(msg.content)[:100].replace("\n", " ")
                console.print(
                    f"     [dim]✅ tool result [{msg.name}] → [italic]{preview}[/italic][/dim]"
                )


def _parse_gemini_content(raw: any) -> str | None:
    """
    Gemini via LangChain sometimes returns content as a list of mixed items:
      ['.', {'type': 'text', 'text': '...', 'extras': {...}}, ...]
    or as a plain string.
    Extracts clean text from any of those shapes.
    """
    # Plain string
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                raw = json.loads(stripped)
            except Exception:
                try:
                    raw = ast.literal_eval(stripped)
                except Exception:
                    return stripped
        else:
            return stripped

    # List shape: ['.', {'type':'text','text':'...'}, ...]
    if isinstance(raw, list):
        texts = []
        for item in raw:
            if isinstance(item, str) and item.strip() and item.strip() != ".":
                texts.append(item.strip())
            elif isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    texts.append(item["text"])
        result = "\n".join(texts).strip()
        return result if result else None

    # Dict shape: {'type':'text','text':'...'}
    if isinstance(raw, dict) and "text" in raw:
        return str(raw["text"]).strip()

    return str(raw).strip() if raw else None


def _extract_final_text(messages: list) -> str:
    """Pull the last meaningful AIMessage text out of messages list."""
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue

        raw = msg.content
        if not raw:
            continue

        text = _parse_gemini_content(raw)
        if not text:
            continue

        # Skip internal supervisor routing tags
        if text.startswith("[Supervisor]") or text.startswith("[supervisor]"):
            continue

        return text

    return "I'm sorry, I couldn't process your request right now."


# ═════════════════════════════════════════════════════════════════════════════
# CORE STREAMING RUNNER
# ═════════════════════════════════════════════════════════════════════════════

async def run_agent_streaming(
    user_message:             str,
    conversation_id:          str,
    lender_id:                str,
    current_state_prompt:     str,
    support_system_variables: dict,
) -> str:
    """
    Runs agent for one user message turn.
    Uses module-level agent — no rebuild per turn.
    LLMs fetched from registry via thread_id in config.
    """
    config = {
        "configurable": {
            "thread_id": conversation_id,   # registry lookup key
        }
    }

    state = {
        "messages":                 [HumanMessage(content=user_message)],
        "user_id":                  TEST_USER_ID,
        "lender_id":                lender_id,
        "session_id":               conversation_id,
        "wa_message_id":            f"wamid_{conversation_id}_{int(time.time())}",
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
        "support_system_prompt":    None,   # entry_node sets from build_graph closure
        "supervisor_system_prompt": None,   # entry_node sets from build_graph closure
        "current_state_prompt":     current_state_prompt,
        "support_system_variables": support_system_variables,
    }

    console.print(Rule("[dim]⚙  agent thinking…[/dim]", style="dim"))

    try:
        # Stream for live node visibility
        async for event in agent.astream(state, config=config, stream_mode="updates"):
            print_stream_event(event)

        # Read frozen final state from checkpointer — zero extra LLM cost
        final_state = await agent.aget_state(config)
        messages    = final_state.values.get("messages", [])
        return _extract_final_text(messages)

    except Exception as exc:
        logger.error(
            "[run_agent_streaming] Agent error conv=%s: %s",
            conversation_id, exc
        )
        return "I'm facing a technical issue. A team member will contact you shortly."


# ═════════════════════════════════════════════════════════════════════════════
# WHATSAPP-STYLE CHAT LOOP
# ═════════════════════════════════════════════════════════════════════════════

async def run_chat() -> None:
    # ── Register LLMs once before loop starts ─────────────────────────────────
    await setup()

    console.print()
    console.print(
        Panel(
            "[bold white]HDB Finance — WhatsApp Support[/bold white]\n"
            "[dim]Powered by Priya 🤖  |  Type [bold]exit[/bold] to quit[/dim]",
            border_style = "green",
            box          = box.ROUNDED,
            expand       = False,
        )
    )
    console.print()

    # ── Test config — in production these come from UI per message ────────────
    conversation_id          = TEST_THREAD_ID
    lender_id                = TEST_LENDER_ID
    current_state_prompt     = "RPC state: Confirm you are speaking with {name}..."
    support_system_variables = {
        "name":      "Ramesh",
        "emiAmount": "5200",
        "dueDate":   "15 June 2026",
    }

    while True:
        try:
            user_input = console.input("[bold green]You ▸ [/bold green]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "bye"}:
            console.print(
                Panel("[dim]Goodbye! 👋[/dim]", border_style="dim", expand=False)
            )
            break

        print_user_bubble(user_input)
        console.print()

        with console.status("[cyan]Priya is typing…[/cyan]", spinner="dots"):
            reply = await run_agent_streaming(
                user_message             = user_input,
                conversation_id          = conversation_id,
                lender_id                = lender_id,
                current_state_prompt     = current_state_prompt,
                support_system_variables = support_system_variables,
            )

        console.print()
        print_agent_bubble(reply)
        console.print()


# ═════════════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    asyncio.run(run_chat())