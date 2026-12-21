"""Health endpoint tests for Dellivery NDR Rescue."""

from fastapi.testclient import TestClient

from app.config import load_settings, settings
from app.main import app


def test_health_returns_ok() -> None:
    """Verify GET /health returns HTTP 200 and expected status payload."""
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "eval_hooks_enabled": settings.enable_eval_hooks,
    }


def test_eval_hooks_defaults_to_false(monkeypatch, tmp_path) -> None:
    """Verify ENABLE_EVAL_HOOKS defaults to false when unset and isolated from .env."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("ENABLE_EVAL_HOOKS", raising=False)
    loaded = load_settings()
    assert loaded.enable_eval_hooks is False
