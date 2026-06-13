import os

# "memory" or "redis"
REGISTRY_BACKEND = os.getenv("REGISTRY_BACKEND", "memory")

REDIS_URL        = os.getenv("REDIS_URL", "redis://localhost:6379")
REDIS_TTL_HOURS  = int(os.getenv("REDIS_TTL_HOURS", "24"))
REDIS_TTL        = REDIS_TTL_HOURS * 3600   # seconds