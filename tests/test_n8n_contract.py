import hashlib
import hmac
import json
import os
import subprocess
import uuid

import httpx
import pytest

if os.getenv("RUN_N8N_CONTRACT") != "1":
    pytest.skip(
        "set RUN_N8N_CONTRACT=1 to run the disposable n8n contract stack",
        allow_module_level=True,
    )

N8N_URL = os.getenv("N8N_URL", "http://127.0.0.1:5678").rstrip("/")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.fail(f"{name} is required for the n8n contract test")
    assert value is not None
    return value


def synthetic_ticket() -> dict[str, str]:
    suffix = uuid.uuid4().hex
    return {
        "ticket_id": f"CONTRACT-{suffix}",
        "message": "I need help resetting my password",
    }


def test_n8n_forwards_a_signed_idempotent_request():
    payload = synthetic_ticket()
    headers = {
        "X-SupportOps-Inbound-Token": required_env("N8N_INBOUND_TOKEN"),
        "Idempotency-Key": f"contract-{uuid.uuid4().hex}",
    }

    first = httpx.post(
        f"{N8N_URL}/webhook/support-ticket",
        json=payload,
        headers=headers,
        timeout=30,
    )
    assert first.status_code == 200, first.text
    response = first.json()
    assert response["ticket_id"] == payload["ticket_id"]
    assert response["status"] in {"answered", "human_review"}
    assert response["human_review"] is (response["status"] == "human_review")

    replay = httpx.post(
        f"{N8N_URL}/webhook/support-ticket",
        json=payload,
        headers=headers,
        timeout=30,
    )
    assert replay.status_code == 200, replay.text
    assert replay.json() == response


def test_n8n_rejects_a_missing_inbound_token():
    response = httpx.post(
        f"{N8N_URL}/webhook/support-ticket",
        json=synthetic_ticket(),
        headers={"Idempotency-Key": f"contract-{uuid.uuid4().hex}"},
        timeout=30,
    )

    assert response.status_code == 500


def test_n8n_rejects_a_missing_idempotency_key():
    response = httpx.post(
        f"{N8N_URL}/webhook/support-ticket",
        json=synthetic_ticket(),
        headers={"X-SupportOps-Inbound-Token": required_env("N8N_INBOUND_TOKEN")},
        timeout=30,
    )

    assert response.status_code == 500


def test_api_rejects_a_body_changed_after_signing():
    original = synthetic_ticket()
    raw = json.dumps(original, separators=(",", ":")).encode()
    signature = "sha256=" + hmac.new(
        required_env("CONTRACT_WEBHOOK_SECRET").encode(), raw, hashlib.sha256
    ).hexdigest()
    tampered = json.dumps(
        {**original, "message": "tampered after signing"}, separators=(",", ":")
    ).encode()

    response = httpx.post(
        f"{API_URL}/webhooks/support",
        content=tampered,
        headers={
            "X-API-Key": required_env("CONTRACT_API_KEY"),
            "X-Signature-256": signature,
            "Idempotency-Key": f"contract-{uuid.uuid4().hex}",
            "Content-Type": "application/json",
        },
        timeout=30,
    )

    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "invalid_signature"


def queue_sql(query: str) -> str:
    return subprocess.check_output(
        ["docker", "exec", required_env("CONTRACT_POSTGRES_CONTAINER"),
         "psql", "-U", "n8n", "-d", "supportops_review", "-v", "ON_ERROR_STOP=1", "-Atc", query],
        text=True,
    ).strip()


class LoseSuccessfulResponse(httpx.HTTPTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        # Run the real workflow, then simulate losing its response after commit.
        response = super().handle_request(request)
        try:
            assert response.status_code == 200, response.read()
            response.read()
        finally:
            response.close()
        raise httpx.ReadTimeout("simulated lost response after queue write", request=request)


def test_n8n_writes_review_queue_once_per_handoff():
    excerpt = "The password reset code is sent to the email inbox on your account."
    doc = httpx.post(
        f"{API_URL}/documents",
        json={"title": "Reset code", "content": excerpt, "source": "kb://synthetic-reset"},
        headers={"X-API-Key": required_env("CONTRACT_API_KEY")},
        timeout=30,
    )
    doc.raise_for_status()
    original = "I can’t access the email inbox for my password reset code. How do I recover my account?"
    reason = (
        "The docs explain where the reset code is sent, but don’t provide a "
        "recovery path for customers who can’t access that inbox."
    )

    def send(suffix, question, transport=None):
        with httpx.Client(transport=transport, trust_env=False, timeout=30) as client:
            return client.post(
                f"{N8N_URL}/webhook/support-ticket",
                json={"ticket_id": suffix, "message": question},
                headers={
                    "X-SupportOps-Inbound-Token": required_env("N8N_INBOUND_TOKEN"),
                    "Idempotency-Key": f"queue-{suffix}",
                },
            )

    def rows():
        return json.loads(queue_sql("""
            SELECT COALESCE(json_agg(r ORDER BY ticket_id), '[]')
              FROM review_tickets r WHERE ticket_id LIKE 'QUEUE-%';
        """))

    assert rows() == []
    answer = send("QUEUE-ANSWER", "Where is my password reset code sent?")
    assert answer.status_code == 200, answer.text
    assert answer.json()["status"] == "answered"
    assert rows() == []

    with pytest.raises(httpx.ReadTimeout):
        send("QUEUE-FIRST", original, LoseSuccessfulResponse())
    first, = rows()
    assert first["question"] == original
    assert first["reason"] == reason
    assert first["excerpts"] == [{
        "title": "Reset code", "source": "kb://synthetic-reset", "text": excerpt,
    }]

    for _ in range(2):
        replay = send("QUEUE-FIRST", original)
        assert replay.status_code == 200, replay.text
        assert replay.json()["handoff_id"] == first["handoff_id"]
        assert rows() == [first]

    second = send("QUEUE-SECOND", original)
    assert second.status_code == 200, second.text
    assert second.json()["handoff_id"] != first["handoff_id"]
    assert [r["handoff_id"] for r in rows()] == [first["handoff_id"], second.json()["handoff_id"]]

    queue_sql("ALTER TABLE review_tickets RENAME TO unavailable_review_tickets")
    try:
        failed = send("QUEUE-FAILED", original)
        assert failed.status_code >= 500, failed.text
    finally:
        queue_sql("ALTER TABLE unavailable_review_tickets RENAME TO review_tickets")
    assert len(rows()) == 2
    recovered = send("QUEUE-FAILED", original)
    assert recovered.status_code == 200, recovered.text
    assert len(rows()) == 3
