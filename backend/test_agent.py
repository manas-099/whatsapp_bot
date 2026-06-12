import os
import asyncio
import logging
import json
from agent.agent_builder import build_agent
from agent.agent_builder import build_system_prompt
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
logger = logging.getLogger(__name__)
agent, memory = build_agent(save_graph_image=True)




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
                content = str(msg.content).strip()
                # Try to extract the 'text' key if content is a JSON or Python list/dict string
                if (content.startswith('[') and content.endswith(']')) or (content.startswith('{') and content.endswith('}')):
                    try:
                        import ast
                        try:
                            data = json.loads(content)
                        except Exception:
                            data = ast.literal_eval(content)
                        
                        if isinstance(data, list) and len(data) > 0:
                            item = data[0]
                            if isinstance(item, list) and len(item) > 0:
                                item = item[0]
                            if isinstance(item, dict) and 'text' in item:
                                return str(item['text'])
                        elif isinstance(data, dict) and 'text' in data:
                            return str(data['text'])
                    except Exception as e:
                        logger.warning("Failed to parse structured agent reply: %s", e)
                
                return content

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
