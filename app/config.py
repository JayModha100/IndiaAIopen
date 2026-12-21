"""Configuration management for Dellivery NDR Rescue."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common boolean environment variable values."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    tms_base_url: str
    tms_api_key: str
    llm_api_key: str
    llm_model: str
    database_url: str
    enable_eval_hooks: bool
    app_timezone: str


def load_settings() -> Settings:
    """Load configuration from .env (if present) and process environment."""
    load_dotenv()
    return Settings(
        tms_base_url=os.getenv(
            "TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net"
        ).rstrip("/"),
        tms_api_key=os.getenv("TMS_API_KEY", ""),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./ndr_rescue.db"),
        enable_eval_hooks=_parse_bool(os.getenv("ENABLE_EVAL_HOOKS"), default=False),
        app_timezone=os.getenv("APP_TIMEZONE", "Asia/Kolkata"),
    )


settings = load_settings()
