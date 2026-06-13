import time
import json
import asyncio
import ast
import logging
import os
from langchain_core.messages import HumanMessage, AIMessage
from utils.model_loader import ModelLoader
from backend_2.agent_builder.new_graph_builder import (
    build_graph,
    SupervisorOutput,
    _SUPPORT_TOOLS,
)
from backend_2.agent_builder.prompts import SUPPORT_SYSTEM_PROMPT, SUPERVISOR_SYSTEM_PROMPT

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich.live import Live
from rich.spinner import Spinner
from rich.table import Table
from rich import box
from datetime import datetime

# ── Suppress LangGraph msgpack deserialization warnings ───────────────────────
os.environ.setdefault(
    "LANGGRAPH_ALLOWED_MSGPACK_MODULES",
    "backend_2.agent_builder.new_graph_builder",
)

# ── Logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

console = Console()

# ── Build graph ───────────────────────────────────────────────────────────────
agent, checkpointer = build_graph(
    support_system_prompt=SUPPORT_SYSTEM_PROMPT,
    supervisor_system_prompt=SUPERVISOR_SYSTEM_PROMPT,
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now().strftime("%I:%M %p")


def print_user_bubble(text: str):
    ts = _now()
    content = Text()
    content.append(f"{text}\n", style="bold white")
    content.append(f"  {ts} ✓✓", style="dim green")
    console.print(
        Panel(
            content,
            title="[bold green]You[/bold green]",
            title_align="right",
            border_style="green",
            padding=(0, 2),
            expand=False,
        ),
        justify="right",
    )


def print_agent_bubble(text: str):
    ts = _now()
    content = Text()
    content.append(f"{text}\n", style="white")
    content.append(f"  {ts}", style="dim white")
    console.print(
        Panel(
            content,
            title="[bold cyan]🤖 Priya[/bold cyan]",
            title_align="left",
            border_style="cyan",
            padding=(0, 2),
            expand=False,
        ),
        justify="left",
    )


def print_stream_event(event: dict):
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
    This function extracts the clean text from any of those shapes.
    """
    # ── plain string ──────────────────────────────────────────────────────
    if isinstance(raw, str):
        stripped = raw.strip()
        # might still be a JSON/Python-literal list stored as a string
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                raw = json.loads(stripped)
            except Exception:
                try:
                    raw = ast.literal_eval(stripped)
                except Exception:
                    return stripped  # give up, return as-is

    # ── list shape  ['.', {'type':'text','text':'...'}, ...] ──────────────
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

    # ── dict shape  {'type':'text','text':'...'} ──────────────────────────
    if isinstance(raw, dict) and "text" in raw:
        return str(raw["text"]).strip()

    return str(raw).strip() if raw else None


def _extract_final_text(messages: list) -> str:
    """Pull the last meaningful AIMessage text out of the messages list."""
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue

        # skip empty or supervisor-routing messages
        raw = msg.content
        if not raw:
            continue

        text = _parse_gemini_content(raw)
        if not text:
            continue

        # skip internal supervisor routing tags like "[Supervisor] support | ..."
        if text.startswith("[Supervisor]") or text.startswith("[supervisor]"):
            continue

        return text

    return "I'm sorry, I couldn't process your request right now."


# ── Core streaming runner ─────────────────────────────────────────────────────

async def run_agent_streaming(
    user_message: str,
    conversation_id: int,
    current_state_prompt: str,
    support_system_variables: dict,
) -> str:

    config = {
        "configurable": {
            "thread_id": str(conversation_id),
            "supervisor_llm": "gemini",
            "support_llm": "gemini",
        }
    }

    state = {
        "messages": [HumanMessage(content=user_message)],
        "user_id": "user_001",
        "session_id": "sess_001",
        "wa_message_id": "wamid_001",
        "timestamp": time.time(),
        "supervisor": None,
        "route": None,
        "tool_iterations": 0,
        "user_profile": None,
        "short_term_ctx": None,
        "safe": True,
        "pii_detected": False,
        "blocked_reason": None,
        "cleaned_response": None,
        "formatted_output": None,
        "error": None,
        "error_type": None,
        "wa_send_failed": False,
        "final_response": None,
        "escalate": False,
        "supervisor_llm": None,
        "support_llm": None,
        "support_system_prompt": None,
        "supervisor_system_prompt": None,
        "current_state_prompt": current_state_prompt,
        "support_system_variables": support_system_variables,
    }

    console.print(Rule("[dim]⚙  agent thinking…[/dim]", style="dim"))

    try:
        # Single pass — stream for live visibility, no second ainvoke
        async for event in agent.astream(state, config=config, stream_mode="updates"):
            print_stream_event(event)

        # Read frozen final state from checkpointer — zero LLM cost
        final_state = await agent.aget_state(config)
        messages = final_state.values.get("messages", [])
        return _extract_final_text(messages)

    except Exception as exc:
        logger.error("Agent error conv=%s : %s", conversation_id, exc)
        return "I'm facing a technical issue. A team member will contact you shortly."


# ── WhatsApp-style chat loop ──────────────────────────────────────────────────

async def run_chat():
    console.print()
    console.print(
        Panel(
            "[bold white]HDB Finance — WhatsApp Support[/bold white]\n"
            "[dim]Powered by Priya 🤖  |  Type [bold]exit[/bold] to quit[/dim]",
            border_style="green",
            box=box.ROUNDED,
            expand=False,
        )
    )
    console.print()

    conversation_id = 101
    current_state_prompt = "RPC state: Confirm you are speaking with {name}..."
    support_system_variables = {
        "name": "Ramesh",
        "emiAmount": "5200",
        "dueDate": "15 June 2026",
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
                user_message=user_input,
                conversation_id=conversation_id,
                current_state_prompt=current_state_prompt,
                support_system_variables=support_system_variables,
            )

        console.print()
        print_agent_bubble(reply)
        console.print()


if __name__ == "__main__":
    asyncio.run(run_chat())