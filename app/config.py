"""Runtime settings, read once from the environment (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    llm_api_key: str
    llm_base_url: str | None
    llm_model: str
    llm_reasoning_effort: str | None
    db_path: Path
    knowledge_dir: Path
    max_agent_steps: int = 8
    history_messages: int = 16
    # WhatsApp Cloud API. Empty token = simulator only (nothing is sent to Meta).
    wa_token: str = ""
    wa_phone_number_id: str = ""
    wa_verify_token: str = ""
    wa_app_secret: str = ""
    wa_api_version: str = "v25.0"
    store_name: str = "دار الريحان للعطور"

    @property
    def whatsapp_enabled(self) -> bool:
        return bool(self.wa_token and self.wa_phone_number_id)


def load_settings() -> Settings:
    return Settings(
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/") or None,
        llm_model=os.getenv("LLM_MODEL", "gemini-3.1-flash-lite"),
        llm_reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "low") or None,
        db_path=Path(os.getenv("WASLA_DB_PATH", ROOT / "data" / "wasla.db")),
        knowledge_dir=Path(os.getenv("WASLA_KNOWLEDGE_DIR", ROOT / "knowledge")),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "8")),
        history_messages=int(os.getenv("HISTORY_MESSAGES", "16")),
        wa_token=os.getenv("WHATSAPP_TOKEN", ""),
        wa_phone_number_id=os.getenv("WHATSAPP_PHONE_NUMBER_ID", ""),
        wa_verify_token=os.getenv("WHATSAPP_VERIFY_TOKEN", ""),
        wa_app_secret=os.getenv("WHATSAPP_APP_SECRET", ""),
        wa_api_version=os.getenv("WHATSAPP_API_VERSION", "v25.0"),
        store_name=os.getenv("STORE_NAME", "دار الريحان للعطور"),
    )
