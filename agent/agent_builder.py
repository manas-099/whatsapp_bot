

import os
import asyncio
import logging
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from utils.prompt_loader import load_system_prompt
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from utils.model_loader import ModelLoader
from utils.tools_loader import AgentTools
load_dotenv()
logger = logging.getLogger(__name__)


# ── LLM init ──────────────────────────────────────────────────────────────────
llm_obj=ModelLoader()
llm=_llm=llm_obj.load_llm()
print("_llm  , llm is loaded ",_llm)

#tools
tools = AgentTools.get_tools()
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)


system_prompt = PromptTemplate.from_template(load_system_prompt())
def build_system_prompt(customer_data: dict, history:list) -> str:
    return f"""
{system_prompt.format(customer_data=customer_data,history=history)}
""".strip()

# ── Agent Node ────────────────────────────────────────────────────────────────

def agent_node(state: MessagesState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ══════════════════════════════════════════════════════════════════════════════
# AGENT BUILDER — builds graph, saves PNG, returns compiled agent
# ══════════════════════════════════════════════════════════════════════════════

def build_agent(save_graph_image: bool = True):
    """
    Builds and compiles the LangGraph agent.

    - Saves a PNG of the agent flow to /resources/agent_graph.png
    - Returns: (agent, memory)  ← use agent in other files

    Usage in another file:
        from utils.model_loader import build_agent
        agent, memory = build_agent()
    """
    # ── Graph definition ──────────────────────────────────────────────────────
    tool_node = ToolNode(tools)
    checkpointer = MemorySaver()

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", tool_node)
    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")
    graph_builder.add_edge("agent", END)

    compiled_agent = graph_builder.compile(checkpointer=checkpointer)

    # ── Save graph image ──────────────────────────────────────────────────────
    if save_graph_image:
        try:
            # Always save to /resources/ folder at project root
            resources_dir = Path(__file__).parent.parent / "resources"
            resources_dir.mkdir(parents=True, exist_ok=True)
            image_path = resources_dir / "agent_graph.png"

            png_bytes = compiled_agent.get_graph().draw_mermaid_png()
            image_path.write_bytes(png_bytes)

            logger.info("Agent graph saved → %s", image_path)
            print(f"[model_loader] Agent graph saved → {image_path}")

        except Exception as exc:
            # Non-fatal — agent still works without image
            logger.warning("Could not save graph image: %s", exc)
            print(f"[model_loader] Warning: graph image not saved ({exc})")

    logger.info("Agent built successfully ✓")
    return compiled_agent, checkpointer


# ── Module-level singleton — built once on import ─────────────────────────────
# Other files just import agent + memory directly
agent, memory = build_agent(save_graph_image=True)


# ── Public run function ───────────────────────────────────────────────────────

async def run_agent(
    user_message: str,
    conversation_id: int,
    customer_data: dict,
) -> str:
    """
    One turn of the agent.
    conversation_id → thread_id → isolated memory per user.
    customer_data   → raw CRM JSON passed directly.
    """
    config = {"configurable": {"thread_id": str(conversation_id)}}

    messages = [
        SystemMessage(content=build_system_prompt(customer_data,history=[])),
        HumanMessage(content=user_message),
    ]

    try:
        result = await agent.ainvoke({"messages": messages}, config=config)

        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                return str(msg.content)

        return "I'm sorry, I couldn't process your request right now."

    except Exception as exc:
        logger.error("Agent error conv=%s : %s", conversation_id, exc)
        return "I'm facing a technical issue. A team member will contact you shortly."




async def run_tests():
    print("\n" + "="*60)
    print("  HDB WhatsApp Agent — Test Run")
    print("="*60)
    while True:
        user_input = input("USER > ")
        if not user_input.strip():
            continue

        if user_input.lower() in ["quit", "exit", "bye"]:
            print("Goodbye!")
            break

        reply = await run_agent(
            user_message=user_input,
            conversation_id=101,
            customer_data={},
        
        )
        print(f"PRIYA > {reply}")
        print("\n" + "="*60)
    

    


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )
    asyncio.run(run_tests())
