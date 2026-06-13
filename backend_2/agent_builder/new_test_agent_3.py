import time
import json
import asyncio
import ast
import logging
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
    """Right-aligned green bubble — WhatsApp 'sent' style."""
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
    """Left-aligned white bubble — WhatsApp 'received' style."""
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
    """
    Pretty-print each LangGraph streaming event so you can
    see exactly what node / tool is running in real time.
    """
    for node_name, node_output in event.items():
        if node_name == "__end__":
            continue

        # ── node just ran ─────────────────────────────────────────────────
        console.print(
            f"  [dim]⟶  node [bold yellow]{node_name}[/bold yellow] fired[/dim]"
        )

        if not isinstance(node_output, dict):
            continue

        # ── show route / supervisor decision ─────────────────────────────
        if "route" in node_output and node_output["route"]:
            console.print(
                f"     [dim]↪  route → [bold magenta]{node_output['route']}[/bold magenta][/dim]"
            )

        # ── show any new AI / tool messages ──────────────────────────────
        for msg in node_output.get("messages", []):
            if isinstance(msg, AIMessage):
                # tool calls
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        console.print(
                            f"     [dim]🔧 tool call → [bold blue]{tc.get('name', tc)}[/bold blue][/dim]"
                        )
                # partial text content
                raw = msg.content
                if raw:
                    preview = str(raw)[:120].replace("\n", " ")
                    console.print(
                        f"     [dim]💬 ai → [italic]{preview}{'…' if len(str(raw)) > 120 else ''}[/italic][/dim]"
                    )

            # tool result messages
            elif hasattr(msg, "name") and hasattr(msg, "content"):
                preview = str(msg.content)[:100].replace("\n", " ")
                console.print(
                    f"     [dim]✅ tool result [{msg.name}] → [italic]{preview}[/italic][/dim]"
                )


def _extract_final_text(result: dict) -> str:
    """Pull the last meaningful AIMessage text out of the result."""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            content = str(msg.content).strip()
            if (content.startswith("[") and content.endswith("]")) or \
               (content.startswith("{") and content.endswith("}")):
                try:
                    try:
                        data = json.loads(content)
                    except Exception:
                        data = ast.literal_eval(content)

                    if isinstance(data, list) and data:
                        item = data[0]
                        if isinstance(item, list) and item:
                            item = item[0]
                        if isinstance(item, dict) and "text" in item:
                            return str(item["text"])
                    elif isinstance(data, dict) and "text" in data:
                        return str(data["text"])
                except Exception as e:
                    logger.warning("Failed to parse structured reply: %s", e)
            return content
    return "I'm sorry, I couldn't process your request right now."


# ── Core streaming runner ─────────────────────────────────────────────────────

async def run_agent_streaming(
    user_message: str,
    conversation_id: int,
    current_state_prompt: str,
    support_system_variables: dict,
) -> str:
    """Stream every LangGraph node event, then return the final reply."""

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

    result = None
    try:
        # ── astream_events gives us token/node-level granularity ──────────
        # We use .astream (update mode) for node-level visibility
        async for event in agent.astream(state, config=config, stream_mode="updates"):
            print_stream_event(event)
            result = event  # last event

        # Re-invoke to get the full final state (astream gives partials)
        final = await agent.ainvoke(state, config=config)
        return _extract_final_text(final)

    except Exception as exc:
        logger.error("Agent error conv=%s : %s", conversation_id, exc)
        return "I'm facing a technical issue. A team member will contact you shortly."


# ── WhatsApp-style chat loop ──────────────────────────────────────────────────

async def run_chat():
    # Header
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

        # ── render user bubble ────────────────────────────────────────────
        print_user_bubble(user_input)
        console.print()

        # ── stream + collect reply ────────────────────────────────────────
        with console.status(
            "[cyan]Priya is typing…[/cyan]", spinner="dots"
        ):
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