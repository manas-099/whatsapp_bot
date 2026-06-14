import os

# "memory" or "redis"
REGISTRY_BACKEND = os.getenv("REGISTRY_BACKEND", "memory")

REDIS_URL        = os.getenv("REDIS_URL", "redis://localhost:6379")
REDIS_TTL_HOURS  = int(os.getenv("REDIS_TTL_HOURS", "24"))
REDIS_TTL        = REDIS_TTL_HOURS * 3600   # seconds

# "development" or "production"
ENV = os.getenv("ENV", "development")

# ── Meta WhatsApp Cloud API ─────────────────────────────────────────────────
META_VERIFY_TOKEN  = os.getenv("META_VERIFY_TOKEN", "")
META_APP_SECRET    = os.getenv("META_APP_SECRET", "")
META_API_VERSION   = os.getenv("META_API_VERSION", "v21.0")
META_GRAPH_BASE_URL = os.getenv("META_GRAPH_BASE_URL", "https://graph.facebook.com")

# Default fallback creds (used if lender hasn't provided their own via registry yet)
META_DEFAULT_PHONE_NUMBER_ID = os.getenv("META_DEFAULT_PHONE_NUMBER_ID", "")
META_DEFAULT_ACCESS_TOKEN    = os.getenv("META_DEFAULT_ACCESS_TOKEN", "")