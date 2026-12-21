"""Central configuration for the ResearchMind AI application."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# Ensure data dirs exist
(BASE_DIR / "data" / "papers").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data" / "reports").mkdir(parents=True, exist_ok=True)


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self) -> None:
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "")
        self.groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self.groq_temperature: float = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
        self.groq_max_tokens: int = int(os.getenv("GROQ_MAX_TOKENS", "4000"))
        self.max_revision_attempts: int = int(os.getenv("MAX_REVISION_ATTEMPTS", "2"))
        self.openalex_mailto: str = os.getenv("OPENALEX_MAILTO", "")
        self.request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "30"))
        self.db_path: Path = BASE_DIR / "data" / "researchmind.db"

    def validate(self) -> None:
        if not self.groq_api_key or self.groq_api_key == "your_groq_api_key_here":
            raise ValueError("GROQ_API_KEY is not set. Add it to .env.")

    def masked_key(self) -> str:
        if not self.groq_api_key:
            return "<missing>"
        return self.groq_api_key[:6] + "..." + self.groq_api_key[-4:]


settings = Settings()


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
