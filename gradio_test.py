# gradio_test.py
from __future__ import annotations
import httpx
import gradio as gr
import json
import time
from datetime import datetime

BASE_URL = "http://localhost:8000"
PROVIDERS = ["gemini", "nvidia", "openrouter_liquidai"]

_conversation_id: str | None = None
_logs: list[str] = []

# State machine storage
# { state_name: { "prompt": str, "variables": dict, "transitions": [state_name, ...] } }
_states: dict = {}
_current_state: str | None = None


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _log(msg: str) -> str:
    entry = f"[{_ts()}] {msg}"
    _logs.append(entry)
    return "\n".join(_logs[-200:])


# ═════════════════════════════════════════════════════════════════════════════
# BACKEND CALLS
# ═════════════════════════════════════════════════════════════════════════════

def check_health():
    try:
        r    = httpx.get(f"{BASE_URL}/health", timeout=5)
        data = r.json()
        msg  = (
            f"✅ Server UP\n"
            f"   registry_backend : {data.get('registry_backend')}\n"
            f"   agent_ready      : {data.get('agent_ready')}"
        )
        return msg, _log(f"HEALTH OK — {data}")
    except Exception as e:
        return f"❌ Server DOWN — {e}", _log(f"HEALTH FAIL — {e}")


def start_conversation(
    user_id, lender_id,
    sup_provider, sup_api_key, sup_model,
    sup_provider2, sup_api_key2, sup_model2,
    wa_phone_id, wa_token, customer_wa_number,
):
    global _conversation_id
    payload = {
        "user_id":                  user_id.strip(),
        "lender_id":                lender_id.strip(),
        "supervisor_provider":      sup_provider,
        "supervisor_api_key":       sup_api_key.strip() or None,
        "supervisor_model_name":    sup_model.strip() or None,
        "support_provider":         sup_provider2,
        "support_api_key":          sup_api_key2.strip() or None,
        "support_model_name":       sup_model2.strip() or None,
        "whatsapp_phone_number_id": wa_phone_id.strip() or None,
        "whatsapp_access_token":    wa_token.strip() or None,
        "customer_whatsapp_number": customer_wa_number.strip() or None,
    }
    try:
        r    = httpx.post(f"{BASE_URL}/conversation/start", json=payload, timeout=30)
        data = r.json()
        if r.status_code == 200:
            _conversation_id = data["conversation_id"]
            result = (
                f"✅ Conversation started!\n"
                f"   conversation_id     : {_conversation_id}\n"
                f"   supervisor          : {data['supervisor_provider']} (key={data['supervisor_key_source']}, model={data['supervisor_model_source']})\n"
                f"   support             : {data['support_provider']} (key={data['support_key_source']}, model={data['support_model_source']})\n"
                f"   phone_mapping_set   : {data['phone_mapping_set']}\n"
                f"   whatsapp_validated  : {data['whatsapp_validated']}"
            )
            return result, _conversation_id, _log(f"START OK — thread={_conversation_id}")
        else:
            err = data.get("detail", str(data))
            return f"❌ Error {r.status_code}: {err}", "", _log(f"START FAIL — {err}")
    except Exception as e:
        return f"❌ Exception: {e}", "", _log(f"START EXCEPTION — {e}")


def send_message(conversation_id, history, user_message, current_state_prompt, support_variables_json):
    history = history or []
    if not conversation_id or not conversation_id.strip():
        history.append({"role": "user",      "content": user_message})
        history.append({"role": "assistant", "content": "❌ No conversation started. Go to Setup tab first."})
        return history, _log("SEND FAIL — no conversation_id")

    try:
        variables = json.loads(support_variables_json) if support_variables_json.strip() else {}
    except json.JSONDecodeError as e:
        history.append({"role": "user",      "content": user_message})
        history.append({"role": "assistant", "content": f"❌ Invalid JSON in variables: {e}"})
        return history, _log(f"SEND FAIL — bad JSON: {e}")

    payload = {
        "conversation_id":          conversation_id.strip(),
        "message":                  user_message,
        "current_state_prompt":     current_state_prompt,
        "support_system_variables": variables,
    }
    try:
        t0      = time.time()
        r       = httpx.post(f"{BASE_URL}/conversation/message", json=payload, timeout=60)
        elapsed = round(time.time() - t0, 2)
        data    = r.json()
        if r.status_code == 200:
            reply         = data.get("reply", "")
            wa_failed     = data.get("wa_send_failed", False)
            display_reply = reply
            if wa_failed:
                display_reply += "\n\n⚠️ [WA send failed — reply via API only]"
            history.append({"role": "user",      "content": user_message})
            history.append({"role": "assistant", "content": display_reply})
            return history, _log(f"MESSAGE OK — elapsed={elapsed}s reply_len={len(reply)}")
        else:
            err = data.get("detail", str(data))
            history.append({"role": "user",      "content": user_message})
            history.append({"role": "assistant", "content": f"❌ Error {r.status_code}: {err}"})
            return history, _log(f"MESSAGE FAIL {r.status_code} — {err}")
    except Exception as e:
        history.append({"role": "user",      "content": user_message})
        history.append({"role": "assistant", "content": f"❌ Exception: {e}"})
        return history, _log(f"MESSAGE EXCEPTION — {e}")


def end_conversation(conversation_id):
    global _conversation_id
    if not conversation_id.strip():
        return "❌ No conversation_id", _log("END FAIL — no id")
    try:
        r    = httpx.delete(f"{BASE_URL}/conversation/{conversation_id.strip()}", timeout=10)
        data = r.json()
        if r.status_code == 200:
            _conversation_id = None
            return f"✅ {data.get('message', 'Ended')}", _log(f"END OK — {conversation_id}")
        else:
            err = data.get("detail", str(data))
            return f"❌ {err}", _log(f"END FAIL — {err}")
    except Exception as e:
        return f"❌ Exception: {e}", _log(f"END EXCEPTION — {e}")


# ═════════════════════════════════════════════════════════════════════════════
# STATE MACHINE FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def _render_state_list() -> str:
    if not _states:
        return "No states defined yet."
    lines = []
    for name, data in _states.items():
        marker      = " ◀ ACTIVE" if name == _current_state else ""
        transitions = ", ".join(data["transitions"]) if data["transitions"] else "none"
        lines.append(f"📍 {name}{marker}\n   transitions → [{transitions}]\n   prompt: {data['prompt'][:80]}...")
    return "\n\n".join(lines)


def add_state(state_name, state_prompt, state_variables_json, transitions_raw):
    global _states
    name = state_name.strip()
    if not name:
        return "❌ State name cannot be empty", _render_state_list(), gr.update(choices=list(_states.keys()))

    try:
        variables = json.loads(state_variables_json) if state_variables_json.strip() else {}
    except json.JSONDecodeError as e:
        return f"❌ Invalid variables JSON: {e}", _render_state_list(), gr.update(choices=list(_states.keys()))

    transitions = [t.strip() for t in transitions_raw.split(",") if t.strip()] if transitions_raw.strip() else []

    _states[name] = {
        "prompt":      state_prompt,
        "variables":   variables,
        "transitions": transitions,
    }
    _log(f"STATE ADDED — {name} transitions={transitions}")
    choices = list(_states.keys())
    return f"✅ State '{name}' saved.", _render_state_list(), gr.update(choices=choices)


def delete_state(state_name):
    global _states, _current_state
    if state_name not in _states:
        return f"❌ State '{state_name}' not found", _render_state_list(), gr.update(choices=list(_states.keys()))
    del _states[state_name]
    if _current_state == state_name:
        _current_state = None
    choices = list(_states.keys())
    return f"✅ State '{state_name}' deleted.", _render_state_list(), gr.update(choices=choices)


def set_active_state(state_name):
    global _current_state
    if state_name not in _states:
        return f"❌ State '{state_name}' not found", _render_state_list(), "", "{}", gr.update(choices=[])
    _current_state = state_name
    data           = _states[state_name]
    transitions    = data["transitions"]
    _log(f"ACTIVE STATE → {state_name}")
    return (
        f"✅ Active state set to '{state_name}'",
        _render_state_list(),
        data["prompt"],
        json.dumps(data["variables"], indent=2),
        gr.update(choices=transitions),
    )


def transition_to_state(target_state):
    global _current_state
    if not _current_state:
        return "❌ No active state", _render_state_list(), "", "{}", gr.update(choices=[])
    current_data = _states.get(_current_state, {})
    if target_state not in current_data.get("transitions", []):
        return (
            f"❌ Transition from '{_current_state}' to '{target_state}' not defined",
            _render_state_list(), "", "{}", gr.update(choices=[])
        )
    return set_active_state(target_state)


def load_state_into_chat(state_name):
    """Load a state's prompt and variables directly into chat tab fields."""
    if state_name not in _states:
        return "", "{}", _log(f"LOAD STATE FAIL — {state_name} not found")
    data = _states[state_name]
    return data["prompt"], json.dumps(data["variables"], indent=2), _log(f"LOADED STATE '{state_name}' into chat")


def send_message_with_state(conversation_id, history, user_message, active_state_name):
    """Send message using currently active state's prompt and variables."""
    global _current_state
    if not active_state_name or active_state_name not in _states:
        history = history or []
        history.append({"role": "user",      "content": user_message})
        history.append({"role": "assistant", "content": "❌ No active state selected."})
        return history, _log("STATE SEND FAIL — no active state")

    data      = _states[active_state_name]
    prompt    = data["prompt"]
    variables = json.dumps(data["variables"])
    return send_message(conversation_id, history, user_message, prompt, variables)


def get_transition_choices():
    if not _current_state or _current_state not in _states:
        return gr.update(choices=[])
    return gr.update(choices=_states[_current_state]["transitions"])


def preload_example_states():
    """Load 3 example states for demo."""
    global _states
    _states = {
        "greeting": {
            "prompt":      "Greet the customer {customer_name} warmly. Ask how you can help them today with their loan account.",
            "variables":   {"customer_name": "Ravi"},
            "transitions": ["emi_collection", "escalation"],
        },
        "emi_collection": {
            "prompt":      "You are helping {customer_name} collect their overdue EMI.\nEMI amount is ₹{emi_amount} and due date was {due_date}.\nAsk politely if they can pay today. If yes move to payment_confirmation. If no, offer callback.",
            "variables":   {"customer_name": "Ravi", "emi_amount": "5000", "due_date": "20 June 2026"},
            "transitions": ["payment_confirmation", "callback_scheduled", "escalation"],
        },
        "payment_confirmation": {
            "prompt":      "Customer {customer_name} agreed to pay ₹{emi_amount}.\nSend payment link and confirm amount.\nLoan account: {loan_account}. Link expires in 24 hours.",
            "variables":   {"customer_name": "Ravi", "emi_amount": "5000", "loan_account": "TVS-EMI-4821"},
            "transitions": ["greeting"],
        },
        "callback_scheduled": {
            "prompt":      "Customer {customer_name} cannot pay now.\nSchedule a callback for {callback_time}.\nConfirm the callback time and thank them.",
            "variables":   {"customer_name": "Ravi", "callback_time": "tomorrow morning 10 AM"},
            "transitions": ["greeting"],
        },
        "escalation": {
            "prompt":      "Customer {customer_name} is upset or requested human agent.\nAcknowledge their concern and inform them a human agent will contact them shortly.",
            "variables":   {"customer_name": "Ravi"},
            "transitions": ["greeting"],
        },
    }
    choices = list(_states.keys())
    return (
        f"✅ Loaded {len(_states)} example states.",
        _render_state_list(),
        gr.update(choices=choices),
        gr.update(choices=choices),
    )


# ═════════════════════════════════════════════════════════════════════════════
# GRADIO UI
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(title="WhatsApp Agent — Test UI") as demo:

    gr.Markdown("# 🤖 WhatsApp Agent — End-to-End Test UI")

    conv_id_state        = gr.State("")
    active_state_name_st = gr.State("")

    with gr.Tabs():

        # ══════════════════════════════════════════════════════════════════════
        # TAB 1 — HEALTH
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("🏥 Health"):
            health_btn    = gr.Button("Check Health", variant="primary")
            health_result = gr.Textbox(label="Result", lines=4)
            health_logs   = gr.Textbox(label="Logs",   lines=3)
            health_btn.click(fn=check_health, inputs=[], outputs=[health_result, health_logs])

        # ══════════════════════════════════════════════════════════════════════
        # TAB 2 — SETUP
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("⚙️ Setup"):
            gr.Markdown("### Start conversation — configure both LLMs + WhatsApp")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Identity**")
                    user_id   = gr.Textbox(label="User ID",   value="test_user_001")
                    lender_id = gr.Textbox(label="Lender ID", value="TVS")
                with gr.Column():
                    gr.Markdown("**WhatsApp** *(optional)*")
                    wa_phone_id     = gr.Textbox(label="Phone Number ID", placeholder="from Meta dashboard")
                    wa_token        = gr.Textbox(label="Access Token",    type="password")
                    customer_wa_num = gr.Textbox(label="Customer WA Number", placeholder="919999999999")

            gr.Markdown("---")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**🧠 Supervisor LLM**")
                    sup_provider = gr.Dropdown(choices=PROVIDERS, value="openrouter_liquidai", label="Provider")
                    sup_api_key  = gr.Textbox(label="API Key", type="password")
                    sup_model    = gr.Textbox(label="Model Name", placeholder="mistralai/mistral-7b-instruct:free")
                with gr.Column():
                    gr.Markdown("**🤝 Support LLM**")
                    sup_provider2 = gr.Dropdown(choices=PROVIDERS, value="openrouter_liquidai", label="Provider")
                    sup_api_key2  = gr.Textbox(label="API Key", type="password")
                    sup_model2    = gr.Textbox(label="Model Name", placeholder="liquid/lfm-2.5-1.2b-thinking:free")

            start_btn     = gr.Button("🚀 Start Conversation", variant="primary", size="lg")
            setup_result  = gr.Textbox(label="Result",          lines=8)
            setup_conv_id = gr.Textbox(label="conversation_id", interactive=False)
            setup_logs    = gr.Textbox(label="Logs",            lines=3)

            start_btn.click(
                fn      = start_conversation,
                inputs  = [user_id, lender_id, sup_provider, sup_api_key, sup_model,
                           sup_provider2, sup_api_key2, sup_model2,
                           wa_phone_id, wa_token, customer_wa_num],
                outputs = [setup_result, setup_conv_id, setup_logs],
            )
            setup_conv_id.change(fn=lambda x: x, inputs=setup_conv_id, outputs=conv_id_state)

        # ══════════════════════════════════════════════════════════════════════
        # TAB 3 — STATE MACHINE
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("🔀 State Machine"):
            gr.Markdown("### Define states, set transitions, test state-based prompting")

            with gr.Row():
                preload_btn = gr.Button("📦 Load Example States (5 states)", variant="secondary")

            gr.Markdown("---")

            with gr.Row():
                # ── Left: define a state ──────────────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("#### ➕ Add / Edit State")
                    new_state_name  = gr.Textbox(label="State Name", placeholder="e.g. emi_collection")
                    new_state_prompt = gr.Textbox(
                        label       = "State Prompt",
                        lines       = 6,
                        placeholder = "You are helping {customer_name} collect EMI of ₹{emi_amount}...",
                    )
                    new_state_vars  = gr.Textbox(
                        label = "Variables JSON",
                        lines = 4,
                        value = '{\n  "customer_name": "Ravi"\n}',
                    )
                    new_transitions = gr.Textbox(
                        label       = "Transitions (comma separated state names)",
                        placeholder = "payment_confirmation, callback_scheduled, escalation",
                    )
                    with gr.Row():
                        add_state_btn    = gr.Button("💾 Save State",   variant="primary")
                        delete_state_btn = gr.Button("🗑️ Delete State", variant="stop")

                    state_msg = gr.Textbox(label="Status", lines=2, interactive=False)

                # ── Right: state list + activate ─────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("#### 📋 All States")
                    state_list_display = gr.Textbox(
                        label       = "Defined States",
                        lines       = 16,
                        interactive = False,
                        value       = "No states defined yet.",
                    )
                    state_selector = gr.Dropdown(
                        choices = [],
                        label   = "Select State to Activate",
                    )
                    activate_btn = gr.Button("▶ Set as Active State", variant="primary")

            gr.Markdown("---")
            gr.Markdown("#### 🔁 Active State & Transitions")

            with gr.Row():
                with gr.Column():
                    active_state_display = gr.Textbox(label="Active State", interactive=False)
                    active_prompt_view   = gr.Textbox(label="Active Prompt", lines=5, interactive=False)
                    active_vars_view     = gr.Textbox(label="Active Variables", lines=4, interactive=False)
                with gr.Column():
                    transition_selector = gr.Dropdown(choices=[], label="Transition To →")
                    transition_btn      = gr.Button("➡ Transition to Next State", variant="secondary")
                    transition_msg      = gr.Textbox(label="Transition Status", lines=2, interactive=False)
                    load_to_chat_btn    = gr.Button("📤 Load Active State into Chat Tab", variant="primary")
                    load_msg            = gr.Textbox(label="Load Status", lines=1, interactive=False)

            gr.Markdown("---")
            gr.Markdown("#### 💬 Test Chat with Active State")
            gr.Markdown("*Sends message using active state's prompt + variables automatically*")

            state_conv_id  = gr.Textbox(label="conversation_id", placeholder="auto-filled from Setup")
            state_chatbot  = gr.Chatbot(label="State Machine Chat", height=350)
            with gr.Row():
                state_user_msg = gr.Textbox(label="Message", placeholder="Type message...", scale=4)
                state_send_btn = gr.Button("Send ▶", variant="primary", scale=1)
            state_chat_logs = gr.Textbox(label="Logs", lines=3)

            conv_id_state.change(fn=lambda x: x, inputs=conv_id_state, outputs=state_conv_id)

            # ── Button wiring ─────────────────────────────────────────────────

            preload_btn.click(
                fn      = preload_example_states,
                inputs  = [],
                outputs = [state_msg, state_list_display, state_selector,
                           gr.Dropdown(choices=[], label="_dummy")],
            )

            add_state_btn.click(
                fn      = add_state,
                inputs  = [new_state_name, new_state_prompt, new_state_vars, new_transitions],
                outputs = [state_msg, state_list_display, state_selector],
            )

            delete_state_btn.click(
                fn      = delete_state,
                inputs  = [new_state_name],
                outputs = [state_msg, state_list_display, state_selector],
            )

            activate_btn.click(
                fn      = set_active_state,
                inputs  = [state_selector],
                outputs = [active_state_display, state_list_display,
                           active_prompt_view, active_vars_view, transition_selector],
            )

            transition_btn.click(
                fn      = transition_to_state,
                inputs  = [transition_selector],
                outputs = [transition_msg, state_list_display,
                           active_prompt_view, active_vars_view, transition_selector],
            ).then(
                fn      = lambda x: x,
                inputs  = [transition_selector],
                outputs = [active_state_display],
            )

            load_to_chat_btn.click(
                fn      = lambda: (_states.get(_current_state, {}).get("prompt", ""),
                                   json.dumps(_states.get(_current_state, {}).get("variables", {}), indent=2),
                                   _log(f"Loaded '{_current_state}' into chat")),
                inputs  = [],
                outputs = [load_msg, load_msg, load_msg],
            )

            def state_send(conv_id, history, msg, active_st):
                if not msg.strip():
                    return history or [], _log("empty message ignored")
                return send_message_with_state(conv_id, history, msg, active_st)

            state_send_btn.click(
                fn      = state_send,
                inputs  = [state_conv_id, state_chatbot, state_user_msg, active_state_display],
                outputs = [state_chatbot, state_chat_logs],
            ).then(fn=lambda: "", outputs=state_user_msg)

            state_user_msg.submit(
                fn      = state_send,
                inputs  = [state_conv_id, state_chatbot, state_user_msg, active_state_display],
                outputs = [state_chatbot, state_chat_logs],
            ).then(fn=lambda: "", outputs=state_user_msg)

        # ══════════════════════════════════════════════════════════════════════
        # TAB 4 — CHAT (manual prompt)
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("💬 Chat"):
            gr.Markdown("### Manual chat — set prompt and variables per message")

            chat_conv_id = gr.Textbox(label="conversation_id", placeholder="auto-filled from Setup")
            conv_id_state.change(fn=lambda x: x, inputs=conv_id_state, outputs=chat_conv_id)

            with gr.Row():
                with gr.Column(scale=2):
                    state_prompt = gr.Textbox(label="State Prompt", lines=6,
                        placeholder="You are helping {customer_name} with their EMI...")
                with gr.Column(scale=1):
                    support_vars = gr.Textbox(label="Variables JSON", lines=6,
                        value='{\n  "customer_name": "Ravi",\n  "emi_amount": "5000",\n  "due_date": "20 June 2026"\n}')

            chatbot  = gr.Chatbot(label="Conversation", height=400)
            with gr.Row():
                user_msg = gr.Textbox(label="Your Message", placeholder="Type...", scale=4)
                send_btn = gr.Button("Send ▶", variant="primary", scale=1)
            chat_logs = gr.Textbox(label="Logs", lines=4)

            def submit(conv_id, history, msg, sp, sv):
                if not msg.strip():
                    return history or [], _log("empty message ignored")
                return send_message(conv_id, history, msg, sp, sv)

            send_btn.click(
                fn=submit, inputs=[chat_conv_id, chatbot, user_msg, state_prompt, support_vars],
                outputs=[chatbot, chat_logs],
            ).then(fn=lambda: "", outputs=user_msg)

            user_msg.submit(
                fn=submit, inputs=[chat_conv_id, chatbot, user_msg, state_prompt, support_vars],
                outputs=[chatbot, chat_logs],
            ).then(fn=lambda: "", outputs=user_msg)

        # ══════════════════════════════════════════════════════════════════════
        # TAB 5 — END
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("🗑️ End"):
            end_conv_id = gr.Textbox(label="conversation_id")
            conv_id_state.change(fn=lambda x: x, inputs=conv_id_state, outputs=end_conv_id)
            end_btn    = gr.Button("End Conversation", variant="stop")
            end_result = gr.Textbox(label="Result", lines=3)
            end_logs   = gr.Textbox(label="Logs",   lines=3)
            end_btn.click(fn=end_conversation, inputs=[end_conv_id], outputs=[end_result, end_logs])

        # ══════════════════════════════════════════════════════════════════════
        # TAB 6 — ALL LOGS
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("📋 Logs"):
            all_logs    = gr.Textbox(label="All Logs", lines=30)
            with gr.Row():
                refresh_btn = gr.Button("Refresh")
                clear_btn   = gr.Button("Clear", variant="stop")
            refresh_btn.click(fn=lambda: "\n".join(_logs[-200:]), outputs=all_logs)
            clear_btn.click(fn=lambda: (_logs.clear() or ""), outputs=all_logs)


if __name__ == "__main__":
    demo.launch(
        server_name = "localhost",
        server_port = 7860,
        share       = False,
        theme       = gr.themes.Soft(),
    )