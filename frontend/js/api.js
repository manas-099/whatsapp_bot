// ── API base URL — change to your ngrok/server URL ──
const API_BASE = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1'
  ? 'http://localhost:8000'
  : window.location.origin;

const API = {

  async startConversation({ userId, lenderId, supervisorProvider, supportProvider,
    supervisorApiKey, supportApiKey, supervisorModelName, supportModelName,
    whatsappPhoneNumberId, whatsappAccessToken, customerWhatsappNumber }) {
    const r = await fetch(`${API_BASE}/conversation/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: userId,
        lender_id: lenderId,
        supervisor_provider: supervisorProvider,
        support_provider: supportProvider,
        supervisor_api_key: supervisorApiKey || null,
        support_api_key: supportApiKey || null,
        supervisor_model_name: supervisorModelName || null,
        support_model_name: supportModelName || null,
        whatsapp_phone_number_id: whatsappPhoneNumberId || null,
        whatsapp_access_token: whatsappAccessToken || null,
        customer_whatsapp_number: customerWhatsappNumber || null,
      }),
    });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    return r.json();
  },

  async sendMessage({ conversationId, message, currentStatePrompt, variables }) {
    const r = await fetch(`${API_BASE}/conversation/message`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        conversation_id: conversationId,
        message: message,
        current_state_prompt: currentStatePrompt || '',
        support_system_variables: variables || {},
      }),
    });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    return r.json();
  },

  async endConversation(conversationId) {
    const r = await fetch(`${API_BASE}/conversation/${conversationId}`, { method: 'DELETE' });
    if (!r.ok) throw new Error(r.statusText);
    return r.json();
  },

  async getConversations(lenderId) {
    const q = lenderId ? `?lender_id=${lenderId}` : '';
    const r = await fetch(`${API_BASE}/conversations${q}`);
    if (!r.ok) throw new Error(r.statusText);
    return r.json();
  },

  async getLenders() {
    const r = await fetch(`${API_BASE}/lenders`);
    if (!r.ok) throw new Error(r.statusText);
    return r.json();
  },

  async registerLender({ lenderId, whatsappPhoneNumberId, whatsappAccessToken, whatsappVerifyToken }) {
    const r = await fetch(`${API_BASE}/lenders/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        lender_id: lenderId,
        whatsapp_phone_number_id: whatsappPhoneNumberId,
        whatsapp_access_token: whatsappAccessToken,
        whatsapp_verify_token: whatsappVerifyToken,
      }),
    });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || r.statusText); }
    return r.json();
  },

  async getWebhookConfig() {
    const r = await fetch(`${API_BASE}/dev/config`);
    if (!r.ok) throw new Error(r.statusText);
    return r.json();
  },

  async healthCheck() {
    try {
      const r = await fetch(`${API_BASE}/health`);
      return r.ok;
    } catch { return false; }
  },
};