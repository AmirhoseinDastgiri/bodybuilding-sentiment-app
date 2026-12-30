"""Load UTF-8 prompt assets beside the application, independent of the working directory."""

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str) -> str:
    """Read the exact prompt text; whitespace and literal braces are significant."""
    return (PROMPT_DIR / name).read_text(encoding="utf-8")
