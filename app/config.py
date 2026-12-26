"""Configuration management for Dellivery NDR Rescue."""

from dataclasses import dataclass, field
import math
import os

from cryptography.fernet import Fernet
from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common boolean environment variable values."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, *, minimum: int = 1) -> int:
    """Parse positive integer environment variable values with safe fallback."""
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def _parse_optional_non_negative_float(name: str, value: str | None) -> float | None:
    """Parse an optional non-negative finite float; return None when unset."""
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative number.") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return parsed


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
    enable_poller: bool = False
    poll_interval_seconds: int = 120
    enable_reminder_sweep: bool = False
    reminder_sweep_interval_seconds: int = 1800
    reminder_after_minutes: int = 30
    escalate_after_minutes: int = 60
    outreach_batch_size: int = 25
    ops_auth_enabled: bool = True
    ops_username: str = "ops"
    ops_password: str = ""
    webhook_secret: str = field(default="", repr=False)
    credential_encryption_key: str = field(default="", repr=False)
    eval_credential_ttl_minutes: int = 60
    risk_high_min_attempt: int = 2
    risk_high_cod_amount: int = 1000
    risk_medium_min_attempt: int = 2
    ops_poll_default_max_pages: int = 2
    llm_input_cost_per_1m_usd: float | None = None
    llm_output_cost_per_1m_usd: float | None = None
    usd_to_inr: float | None = None


def require_llm_pricing(cfg: Settings | None = None) -> tuple[float, float, float]:
    """Return configured (input_usd_per_1m, output_usd_per_1m, usd_to_inr) or fail loudly."""
    target = cfg or settings
    missing: list[str] = []
    if target.llm_input_cost_per_1m_usd is None:
        missing.append("LLM_INPUT_COST_PER_1M_USD")
    if target.llm_output_cost_per_1m_usd is None:
        missing.append("LLM_OUTPUT_COST_PER_1M_USD")
    if target.usd_to_inr is None:
        missing.append("USD_TO_INR")
    if missing:
        raise ValueError(
            "Missing required LLM pricing environment variable(s): "
            + ", ".join(missing)
            + ". Pricing has no model-tied defaults; set explicit values for the active LLM_MODEL."
        )
    return (
        target.llm_input_cost_per_1m_usd,
        target.llm_output_cost_per_1m_usd,
        target.usd_to_inr,
    )


def load_settings() -> Settings:
    """Load configuration from .env (if present) and process environment."""
    load_dotenv()
    key = os.getenv("CREDENTIAL_ENCRYPTION_KEY", "").strip()
    production = _parse_bool(os.getenv("RENDER")) or any(
        os.getenv(name, "").strip().lower() in {"prod", "production"}
        for name in ("APP_ENV", "ENVIRONMENT")
    )
    if production and not key:
        raise ValueError("CREDENTIAL_ENCRYPTION_KEY is required in production.")
    if key:
        Fernet(key)
    loaded = Settings(
        credential_encryption_key=key,
        eval_credential_ttl_minutes=_parse_int(os.getenv("EVAL_CREDENTIAL_TTL_MINUTES"), 60),
        tms_base_url=os.getenv(
            "TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net"
        ).rstrip("/"),
        tms_api_key=os.getenv("TMS_API_KEY", ""),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./ndr_rescue.db"),
        enable_eval_hooks=_parse_bool(os.getenv("ENABLE_EVAL_HOOKS"), default=False),
        app_timezone=os.getenv("APP_TIMEZONE", "Asia/Kolkata"),
        enable_poller=_parse_bool(os.getenv("ENABLE_POLLER"), default=False),
        poll_interval_seconds=_parse_int(
            os.getenv("POLL_INTERVAL_SECONDS"), 120, minimum=5
        ),
        enable_reminder_sweep=_parse_bool(
            os.getenv("ENABLE_REMINDER_SWEEP"), default=False
        ),
        reminder_sweep_interval_seconds=_parse_int(
            os.getenv("REMINDER_SWEEP_INTERVAL_SECONDS"), 1800, minimum=5
        ),
        reminder_after_minutes=_parse_int(
            os.getenv("REMINDER_AFTER_MINUTES"), 30, minimum=1
        ),
        escalate_after_minutes=_parse_int(
            os.getenv("ESCALATE_AFTER_MINUTES"), 60, minimum=1
        ),
        outreach_batch_size=_parse_int(os.getenv("OUTREACH_BATCH_SIZE"), 25, minimum=0),
        ops_auth_enabled=_parse_bool(os.getenv("OPS_AUTH_ENABLED"), default=True),
        ops_username=os.getenv("OPS_USERNAME", "ops"),
        ops_password=os.getenv("OPS_PASSWORD", ""),
        webhook_secret=os.getenv("WEBHOOK_SECRET", ""),
        risk_high_min_attempt=_parse_int(
            os.getenv("RISK_HIGH_MIN_ATTEMPT"), 2, minimum=1
        ),
        risk_high_cod_amount=_parse_int(
            os.getenv("RISK_HIGH_COD_AMOUNT"), 1000, minimum=0
        ),
        risk_medium_min_attempt=_parse_int(
            os.getenv("RISK_MEDIUM_MIN_ATTEMPT"), 2, minimum=1
        ),
        ops_poll_default_max_pages=_parse_int(
            os.getenv("OPS_POLL_DEFAULT_MAX_PAGES"), 2, minimum=1
        ),
        llm_input_cost_per_1m_usd=_parse_optional_non_negative_float(
            "LLM_INPUT_COST_PER_1M_USD", os.getenv("LLM_INPUT_COST_PER_1M_USD")
        ),
        llm_output_cost_per_1m_usd=_parse_optional_non_negative_float(
            "LLM_OUTPUT_COST_PER_1M_USD", os.getenv("LLM_OUTPUT_COST_PER_1M_USD")
        ),
        usd_to_inr=_parse_optional_non_negative_float(
            "USD_TO_INR", os.getenv("USD_TO_INR")
        ),
    )
    if loaded.llm_api_key.strip():
        require_llm_pricing(loaded)
    return loaded


settings = load_settings()
