"""Offline authorization, credential lifecycle and logging checks."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import logging

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import text

from app.access_policy import (
    EvalCredentialExpiredError, decrypt_eval_credential, encrypt_eval_credential,
    purge_expired_eval_credentials,
)
from app.config import load_settings, settings
from app.db import create_db_engine, create_session_factory, init_db
from app.main import app
from app.models import Conversation, Message
from app.poller import sweep_no_reply_reminders
from app.state_store import (
    create_conversation, record_phone_opt_out, serialize_conversation, upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient

AUTH = ("ops", "offline-test-password")
EVAL = "synthetic-evaluator"
OPS = "synthetic-ops"


def ndr(awb):
    return {"awb": awb, "ndr_id": "N-" + awb, "reason_code": "COD_NOT_READY",
            "customer": {"phone": "9000000001"}, "address": {"line1": "Private Place"}}


@pytest.fixture
def api(tmp_path, monkeypatch):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'access.db'}")
    init_db(engine)
    factory = create_session_factory(engine)
    cfg = replace(settings, ops_username=AUTH[0], ops_password=AUTH[1], tms_api_key=OPS,
                  enable_eval_hooks=True, enable_poller=False, llm_api_key="",
                  credential_encryption_key=Fernet.generate_key().decode(),
                  webhook_secret="offline-hook", eval_credential_ttl_minutes=60)
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "GET" and request.url.path == "/v1/ndr":
            return httpx.Response(200, json={"data": [ndr(request.url.params["awb"])]})
        if request.url.path.endswith("/payment-mode"):
            return httpx.Response(200, json={"payment_mode": "prepaid"})
        return httpx.Response(404)

    tms = TMSClient(api_key=OPS, session_factory=factory, transport=httpx.MockTransport(handler))
    for key, value in dict(session_factory=factory, settings_override=cfg, tms_client=tms,
                           owned_tms_client=tms, eval_hooks_enabled=True).items():
        monkeypatch.setattr(app.state, key, value, raising=False)
    try:
        with TestClient(app) as client:
            yield client, factory, cfg, calls
    finally:
        engine.dispose()


def start(client, awb="EV1"):
    response = client.post("/api/eval/conversations", json={"awb": awb, "tms_api_key": EVAL})
    assert response.status_code == 200
    assert set(response.json()) == {"conversation_id", "messages"}
    return response.json()["conversation_id"]


@pytest.mark.parametrize("channel", ["web_chat", "eval"])
def test_foreign_and_eval_routes(api, channel):
    client, factory, cfg, calls = api
    if channel == "eval":
        cid = start(client)
    else:
        with factory() as db:
            upsert_shipment_from_ndr(db, ndr("F1"), tenant_api_key="foreign")
            cid = create_conversation(db, "F1").id
    before = len(calls)
    path = f"/api/ops/conversations/{cid}"
    assert client.get(path).status_code == 401
    assert client.get(f"/api/chat/{cid}").status_code == 404
    assert client.post(f"/api/chat/{cid}/messages", json={"text": "Yes"}).status_code == 404
    for action, body in [("takeover", {"enabled": True}), ("reply", {"text": "Hi"}), ("reminder", {})]:
        assert client.post(f"{path}/{action}", json=body, auth=AUTH).status_code == 403
    result = client.get(path, auth=AUTH)
    if channel == "eval":
        assert result.status_code == 200
        assert all(value not in result.text for value in (EVAL, "enc:v1:", "eval_tms_api_key", "Private Place"))
        app.state.settings_override = replace(cfg, enable_eval_hooks=False)
        assert client.get(path, auth=AUTH).status_code == 403
    else:
        assert result.status_code == 403
    assert len(calls) == before
    with factory() as db:
        assert not db.get(Conversation, cid).human_takeover
        assert db.query(Message).filter_by(sender="customer").count() == 0


def test_phone_suppression_and_both_ownership_checks(api):
    client, factory, _, _ = api
    with factory() as db:
        shipment = upsert_shipment_from_ndr(db, ndr("W1"), tenant_api_key=OPS)
        conv = create_conversation(db, "W1")
        path = f"/api/ops/conversations/{conv.id}"
        conv.human_takeover = True
        record_phone_opt_out(db, shipment.customer_phone, tenant_api_key=OPS)
        assert client.post(path + "/reply", json={"text": "Hi"}, auth=AUTH).status_code == 409
        assert client.post(path + "/reminder", auth=AUTH).status_code == 409
        shipment.tenant_fingerprint = "mismatch"
        db.commit()
        assert client.get(path, auth=AUTH).status_code == 403
        assert client.get(f"/api/chat/{conv.id}").status_code == 404


def test_encrypted_column_api_round_trip_and_real_write_header(api):
    client, factory, cfg, calls = api
    cid = start(client)
    with factory() as db:
        stored = db.execute(text("SELECT eval_tms_api_key FROM conversations WHERE id=:cid"),
                            {"cid": cid}).scalar_one()
        assert stored.startswith("enc:v1:") and EVAL not in stored
        conv = db.get(Conversation, cid)
        assert decrypt_eval_credential(stored, conv, cfg) == EVAL
        assert "eval_tms_api_key" not in serialize_conversation(conv)
        conv.state = "awaiting_confirmation"
        conv.pending_action_json = '{"action":"prepaid"}'
        db.commit()
    response = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Yes"})
    assert response.status_code == 200 and set(response.json()) == {"messages"}
    assert calls[-1].method == "POST" and calls[-1].headers["Authorization"] == f"Bearer {EVAL}"
    with factory() as db:
        conv = db.get(Conversation, cid)
        assert conv.eval_tms_api_key == stored and conv.state == "resolved"
        assert purge_expired_eval_credentials(db, cfg, datetime.now(timezone.utc) + timedelta(minutes=61)) == 1
        db.refresh(conv)
        assert conv.eval_tms_api_key is None


@pytest.mark.parametrize("purge", ["direct", "sweep", "start", "message"])
def test_expired_conversation_is_gone_even_after_purge(api, purge):
    client, factory, cfg, _ = api
    cid = start(client)
    now = datetime.now(timezone.utc)
    with factory() as db:
        conv = db.get(Conversation, cid)
        conv.started_at = now - timedelta(hours=2)
        conv.last_message_at = None
        db.commit()
        if purge == "direct":
            assert purge_expired_eval_credentials(db, cfg, now) == 1
            assert purge_expired_eval_credentials(db, cfg, now) == 0
        elif purge == "sweep":
            sweep_no_reply_reminders(db, now_utc=now, runtime_settings=cfg)
        elif purge == "start":
            start(client, "EV2")
        if purge != "message":
            db.refresh(conv)
            assert conv.eval_tms_api_key is None
    result = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "hello"})
    assert result.status_code == 410 and "expired" in result.text
    with factory() as db:
        assert db.get(Conversation, cid).eval_tms_api_key is None
        assert not db.query(Message).filter_by(sender="customer").count()


def test_legacy_upgrade_exact_ttl_and_invalid_ciphertext(api):
    client, factory, cfg, _ = api
    cid = start(client)
    now = datetime.now(timezone.utc)
    with factory() as db:
        conv = db.get(Conversation, cid)
        conv.started_at = now - timedelta(hours=3)
        conv.last_message_at = now - timedelta(minutes=60)
        assert decrypt_eval_credential(EVAL, conv, cfg, now) == EVAL
        assert conv.eval_tms_api_key.startswith("enc:v1:")
        assert purge_expired_eval_credentials(db, cfg, now) == 0
        with pytest.raises(EvalCredentialExpiredError):
            decrypt_eval_credential("enc:v1:invalid", conv, cfg, now)
        with pytest.raises(EvalCredentialExpiredError):
            decrypt_eval_credential(conv.eval_tms_api_key, conv, cfg, now + timedelta(seconds=1))
        assert conv.eval_tms_api_key is None


def test_webhook_header_only(api):
    client, _, cfg, calls = api
    path = "/api/webhooks/ndr"
    body = {"awb": "W1"}
    for headers in ({}, {"X-Webhook-Secret": "wrong"}):
        assert client.post(path + "?token=" + cfg.webhook_secret, headers=headers, json=body).status_code == 401
    assert not calls
    assert client.post(path, headers={"X-Webhook-Secret": cfg.webhook_secret}, json=body).status_code == 200
    assert len(calls) == 1


def test_redaction_active_on_application_logger(caplog):
    logger = logging.getLogger("app.main")
    logger.warning("Bearer %s tms_api_key=%s phone %s address %s",
                   "bearerPrivate", "keyPrivate", "+91 98765-43210", "near Apollo hospital")
    logger.warning("X-Webhook-Secret: hookPrivate api_key=apiPrivate enc:v1:encryptedPrivate")
    logger.warning("/callback?token=queryPrivate&secret=otherPrivate")
    logger.warning({"tms_api_key": "jsonPrivate"})
    try:
        raise ValueError("exceptionPrivate")
    except ValueError:
        logger.exception("handler failed")
    assert "[REDACTED_SECRET]" in caplog.text
    assert "[PHONE]" in caplog.text and "[ADDRESS]" in caplog.text
    assert all(value not in caplog.text for value in ("Private", "98765", "Apollo"))


def test_production_requires_persistent_valid_key(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CREDENTIAL_ENCRYPTION_KEY", "")
    with pytest.raises(ValueError, match="CREDENTIAL_ENCRYPTION_KEY"):
        load_settings()
    monkeypatch.setenv("CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode())
    cfg = load_settings()
    assert encrypt_eval_credential(EVAL, cfg).startswith("enc:v1:")
    with pytest.raises(ValueError, match="capacity"):
        encrypt_eval_credential("x" * 256, cfg)
