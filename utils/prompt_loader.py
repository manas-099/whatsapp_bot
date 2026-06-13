

from pathlib import Path
import logging
logger = logging.getLogger(__name__)

# from project root
PROMPT_HUB_DIR = Path(__file__).parent.parent / "prompt_hub"


def load_prompt(filename: str) -> str:
    """
    Read any .txt file from prompt_hub/ and return as string.
    
    Usage:
        from utils.prompt_loader import load_prompt
        text = load_prompt("system_prompt.txt")
    """
    file_path = PROMPT_HUB_DIR / filename

    if not file_path.exists():
        logger.error("Prompt file not found: %s", file_path)
        raise FileNotFoundError(f"Prompt file not found: {file_path}")

    text = file_path.read_text(encoding="utf-8").strip()
    logger.info("Loaded prompt: %s (%d chars)", filename, len(text))
    return text


def load_system_prompt() -> str:
    """Shortcut — loads system_prompt.txt directly."""
    return load_prompt("system_prompt.txt")

def load_intent_classification() -> str:
    """Shortcut — loads intent_classification.txt directly."""
    return load_prompt("intent_classification.txt")

def load_support_prompt() -> str:
    """Shortcut — loads support.txt directly."""
    return load_prompt("support.txt")
# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    text = load_system_prompt()
    print(f"Loaded {len(text)} characters\n")
    print(text)