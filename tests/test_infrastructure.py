import json
from pathlib import Path

import yaml

from app.config import AnswerProviderName

ROOT = Path(__file__).resolve().parents[1]


def test_env_example_uses_supported_answer_provider():
    values = dict(
        line.split("=", 1)
        for line in (ROOT / ".env.example").read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    assert values["ANSWER_PROVIDER"] in {provider.value for provider in AnswerProviderName}


def test_n8n_workflow_authenticates_before_forwarding():
    workflow = json.loads((ROOT / "n8n" / "supportops-workflow.json").read_text())
    nodes = {node["name"]: node for node in workflow["nodes"]}

    webhook = nodes["Support Ticket Webhook"]
    assert webhook["webhookId"] == "d76b2ed2-1db5-4cff-bc86-70b3d96d9734"
    assert webhook["parameters"]["path"] == "support-ticket"

    auth_code = nodes["Authenticate Caller"]["parameters"]["jsCode"]
    assert "x-supportops-inbound-token" in auth_code
    assert "SUPPORTOPS_INBOUND_TOKEN" in auth_code
    assert "REPLACE_WITH" not in json.dumps(workflow)

    first_connection = workflow["connections"]["Support Ticket Webhook"]["main"][0][0]
    assert first_connection["node"] == "Authenticate Caller"

    sign_code = nodes["Sign Request"]["parameters"]["jsCode"]
    assert "idempotency-key" in sign_code
    assert "$execution.id" not in sign_code
    assert "Missing Idempotency-Key" in sign_code


def test_compose_is_local_only_and_uses_readiness():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]

    assert services["n8n"]["image"] == "n8nio/n8n:2.47.4"
    assert services["postgres"]["image"] == "postgres:17-alpine"
    assert services["api"]["ports"] == ["127.0.0.1:${API_PORT:-8000}:8000"]
    assert "env_file" not in services["api"]
    assert not any(name.startswith("N8N_") for name in services["api"]["environment"])
    assert services["qdrant"]["ports"] == ["127.0.0.1:${QDRANT_PORT:-6333}:6333"]
    assert services["n8n"]["ports"] == ["127.0.0.1:${N8N_PORT:-5678}:5678"]
    assert "./n8n:/workflows:ro" in services["n8n"]["volumes"]
    assert "/ready" in " ".join(services["api"]["healthcheck"]["test"])
    assert "SUPPORTOPS_INBOUND_TOKEN" in services["n8n"]["environment"]
    assert services["n8n"]["environment"]["NODE_FUNCTION_ALLOW_BUILTIN"] == "crypto"
    assert services["n8n"]["environment"]["N8N_BLOCK_ENV_ACCESS_IN_NODE"] == "false"
    assert services["n8n"]["environment"]["N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS"] == "true"


def test_api_container_runs_as_non_root_on_a_pinned_patched_base():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert dockerfile.startswith(
        "FROM python:3.12-alpine3.23@sha256:"
        "9a7b46da82fe49a9118e0aa7e35ac3b831aa53ad4f4ebf3e16654732bc958a62\n"
    )
    assert "RUN apk upgrade --no-cache" in dockerfile
    assert "addgroup -S supportops" in dockerfile
    assert "adduser -S -G supportops" in dockerfile
    assert "USER supportops" in dockerfile
    dockerignore = (ROOT / ".dockerignore").read_text().splitlines()
    assert ".trivyignore.generated" in dockerignore


def test_vulnerability_scans_are_pinned_cached_and_blocking():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    jobs = workflow["jobs"]

    requirements = (ROOT / "requirements-security.txt").read_text().splitlines()
    assert requirements == ["pip-audit==2.10.1"]

    dependency_steps = jobs["dependency-audit"]["steps"]
    dependency_commands = "\n".join(
        step.get("run", "") for step in dependency_steps if isinstance(step, dict)
    )
    assert "scripts/vulnerability_policy.py pip-audit" in dependency_commands

    image_steps = jobs["container-image-scan"]["steps"]
    image_commands = "\n".join(
        step.get("run", "") for step in image_steps if isinstance(step, dict)
    )
    assert "docker build --tag supportops-ai:scan ." in image_commands
    assert "scripts/vulnerability_policy.py write-trivy-ignore" in image_commands
    assert "--output .trivyignore.generated" in image_commands
    assert (
        'docker run --rm --entrypoint python supportops-ai:scan -c "import app.main"'
        in image_commands
    )

    trivy_step = next(
        step for step in image_steps if str(step.get("uses", "")).startswith("aquasecurity/trivy-action@")
    )
    assert trivy_step["uses"] == (
        "aquasecurity/trivy-action@ed142fd0673e97e23eac54620cfb913e5ce36c25"
    )
    assert trivy_step["env"] == {
        "TRIVY_DB_REPOSITORY": "ghcr.io/aquasecurity/trivy-db:2"
    }
    assert trivy_step["with"] == {
        "image-ref": "supportops-ai:scan",
        "version": "v0.76.2",
        "format": "table",
        "exit-code": "1",
        "ignore-unfixed": "false",
        "vuln-type": "os,library",
        "severity": "HIGH,CRITICAL",
        "scanners": "vuln",
        "cache": "true",
        "cache-dir": ".cache/trivy",
        "trivyignores": ".trivyignore.generated",
    }
    ignore_path = Path(trivy_step["with"]["trivyignores"])
    cache_path = Path(trivy_step["with"]["cache-dir"])
    assert cache_path not in ignore_path.parents
