

import logging
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

class AgentTools:
    """
    All tools available to the HDB WhatsApp agent.
    Currently using mock implementations — no real API calls.
    Replace method bodies with real API calls when ready.


    """

    # ── Tool 1: Payment Link ───────────────────────────────────────────────────

    @staticmethod
    @tool
    def send_payment_link(customer_id: str) -> str:
        """
        Fetch and return the payment link for a customer from CredResolve CRM.
        Call this ONLY when customer explicitly agrees to pay or asks for payment link.
        """
        # TODO: replace with → crm_client.trigger_payment_link(customer_id)
        logger.info("[MOCK] send_payment_link called for customer_id=%s", customer_id)
        return (
            f"Payment link generated successfully.\n"
            f"Link: https://pay.credresolve.com/{customer_id}?token=demo\n"
            f"This link is valid for 24 hours."
        )

    # ── Tool 2: Escalate to Human ─────────────────────────────────────────────

    @staticmethod
    @tool
    def escalate_to_human(reason: str) -> str:
        """
        Escalate conversation to a live human agent in Chatwoot.
        Call this when:
        - Customer is angry or abusive
        - Customer disputes the loan amount
        - Customer explicitly asks for a human or manager
        - Issue cannot be resolved by bot
        """
        # TODO: replace with → chatwoot_client.handoff_to_human(conversation_id)
        logger.info("[MOCK] escalate_to_human called. Reason: %s", reason)
        return (
            f"Escalation triggered successfully.\n"
            f"Reason: {reason}\n"
            f"A human agent will join the conversation shortly."
        )

    # ── Tool 3: Schedule Callback ─────────────────────────────────────────────

    @staticmethod
    @tool
    def schedule_callback(preferred_time: str) -> str:
        """
        Schedule a callback for customer at their preferred time.
        preferred_time values: '+1hr' or 'next_morning'
        Call this when customer says they are busy or asks to be called back.
        """
        # TODO: replace with → session_store.set_callback() + chatwoot private note
        logger.info("[MOCK] schedule_callback called. Time: %s", preferred_time)

        time_label = {
            "+1hr": "within 1 hour",
            "next_morning": "tomorrow morning at 10:00 AM",
        }.get(preferred_time, preferred_time)

        return (
            f"Callback scheduled successfully.\n"
            f"Our team will call you {time_label}.\n"
            f"Reference: CB-{preferred_time.upper().replace('+', '')}"
        )

   


    # ── Return all tools as list ───────────────────────────────────────────────

    @classmethod
    def get_tools(cls) -> list:
        """
        Returns all tools as a list.
        Import and call this in agent_builder.py.

        Example:
            tools = AgentTools.get_tools()
            llm_with_tools = llm.bind_tools(tools)
            tool_node = ToolNode(tools)
        """
        return [
            cls.send_payment_link,
            cls.escalate_to_human,
            cls.schedule_callback,
        ]


# ── Test ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    print("\n" + "="*50)
    print("  AgentTools — Mock Test")
    print("="*50)

    tools = AgentTools.get_tools()
    print(f"\nTotal tools loaded: {len(tools)}")
    for t in tools:
        print(f"  → {t.name}")

    print("\n--- send_payment_link ---")
    print(AgentTools.send_payment_link.invoke({"customer_id": "CUST-4821"}))

    print("\n--- escalate_to_human ---")
    print(AgentTools.escalate_to_human.invoke({"reason": "Customer is disputing loan amount"}))

    print("\n--- schedule_callback ---")
    print(AgentTools.schedule_callback.invoke({"preferred_time": "+1hr"}))

  