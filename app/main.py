"""Minimal FastAPI entrypoint for Dellivery NDR Rescue."""

from fastapi import FastAPI

from app.config import settings

app = FastAPI(title="Dellivery NDR Rescue")


@app.get("/health")
def health() -> dict[str, object]:
    """Return service health status and eval hook availability."""
    return {
        "status": "ok",
        "eval_hooks_enabled": settings.enable_eval_hooks,
    }
