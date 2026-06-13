from __future__ import annotations

import logging
import os
import traceback
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field

from utils.config_loader import load_config

load_dotenv()
logger = logging.getLogger(__name__)


class ConfigLoader:
    def __init__(self):
        logger.info("[ConfigLoader] loading config...")
        self.config = load_config()

    def __getitem__(self, key):
        return self.config[key]


class ModelLoaderError(Exception):
    """Raised when LLM loading fails."""
    pass


class ModelLoader(BaseModel):
    model_provider: Literal['nvidia', 'gemini', 'openrouter_liquidai'] = "gemini"
    api_key:        Optional[str] = None   # UI-supplied key — falls back to env
    model_name:     Optional[str] = None   # UI-supplied model — falls back to config.yaml
    config:         Optional[ConfigLoader] = Field(default=None, exclude=True)

    def model_post_init(self, context: Any) -> None:
        try:
            self.config = ConfigLoader()
        except Exception as e:
            logger.error("[ModelLoader] Failed to load config: %s\n%s", e, traceback.format_exc())
            raise ModelLoaderError(f"Config load failed: {e}") from e

    class Config:
        arbitrary_types_allowed = True

    def _resolve_openrouter_key(self) -> str:
        """Resolve OpenRouter API key — UI key first, env fallback."""
        key = self.api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ModelLoaderError(
                "OpenRouter API key not provided and OPENROUTER_API_KEY not set in environment."
            )
        return key

    def _resolve_google_key(self) -> str:
        """Resolve Google API key — UI key first, env fallback."""
        key = self.api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ModelLoaderError(
                "Google API key not provided and GOOGLE_API_KEY not set in environment."
            )
        return key

    def _resolve_model_name(self, provider_config_key: str) -> str:
        """Resolve model name — UI supplied first, config.yaml fallback."""
        if self.model_name:
            return self.model_name
        try:
            return self.config['llm'][provider_config_key]['model_name']
        except (KeyError, TypeError) as e:
            raise ModelLoaderError(
                f"model_name not provided and config.yaml missing 'llm.{provider_config_key}.model_name': {e}"
            ) from e

    def load_llm(self):
        logger.info("[ModelLoader] loading provider=%s", self.model_provider)

        try:
            if self.model_provider == "gemini":
                api_key    = self._resolve_google_key()
                model_name = self._resolve_model_name("gemini")
                logger.info("[ModelLoader] gemini model=%s", model_name)
                return ChatGoogleGenerativeAI(model=model_name, api_key=api_key)

            elif self.model_provider == "nvidia":
                api_key    = self._resolve_openrouter_key()
                model_name = self._resolve_model_name("nvidia")
                logger.info("[ModelLoader] nvidia model=%s", model_name)
                return ChatOpenRouter(model=model_name, api_key=api_key)

            elif self.model_provider == "openrouter_liquidai":
                api_key    = self._resolve_openrouter_key()
                model_name = self._resolve_model_name("openrouter_liquidai")
                logger.info("[ModelLoader] openrouter_liquidai model=%s", model_name)
                return ChatOpenRouter(model=model_name, api_key=api_key)

            else:
                raise ModelLoaderError(f"Unknown provider: {self.model_provider}")

        except ModelLoaderError:
            raise
        except Exception as e:
            logger.error(
                "[ModelLoader] Unexpected error loading provider=%s: %s\n%s",
                self.model_provider, e, traceback.format_exc(),
            )
            raise ModelLoaderError(f"Failed to load LLM provider '{self.model_provider}': {e}") from e


if __name__ == "__main__":
    obj = ModelLoader()
    print("llm:", obj.load_llm())