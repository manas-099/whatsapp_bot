
from pydantic_settings import BaseSettings
import os
import yaml


def load_config(config_file_path: str = None) -> dict:
    if config_file_path is None:
        # Dynamically determine the directory of this file and locate config/config.yaml
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_file_path = os.path.join(base_dir, "config", "config.yaml")
    with open(config_file_path, "r") as f:
        config = yaml.safe_load(f)
    return config




class Settings(BaseSettings):
    # Chatwoot
    chatwoot_base_url: str = "https://app.chatwoot.com"
    chatwoot_api_token: str
    chatwoot_account_id: str
    chatwoot_agent_bot_token: str = ""  # optional webhook verification

    # Google Gemini
    # google_api_key: str
    # gemini_model: str = "gemini-2.0-flash"

    # CCRM
    credresolve_base_url: str
    credresolve_api_key: str

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # App
    env: str = "development"
    log_level: str = "INFO"
    session_ttl_seconds: int = 3600

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # This ignores extra env vars instead of crashing


settings = Settings()

if __name__ == "__main__":
    cfg = load_config()
    print("✅ Loaded config:", cfg)

