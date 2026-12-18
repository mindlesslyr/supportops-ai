import argparse
import hashlib
import hmac
import json
import os
import sys
from contextlib import chdir
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from typing import Literal
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ValidationError, model_validator

from app.retrieval_evaluation import (
    EvaluationDataError,
    EvaluationDocument,
    load_corpus,
)
from app.schemas import NonBlankStr, QueryResponse, WebhookResponse


class AnswerCase(BaseModel):
    id: NonBlankStr = Field(max_length=200)
    question: NonBlankStr = Field(max_length=4000)
    expected_status: Literal["answered", "human_review"]
    expected_document_ids: list[NonBlankStr]
    required_facts: list[NonBlankStr]
    must_not_claim: list[NonBlankStr] = Field(min_length=1)
    review_reason: NonBlankStr | None = None

    @model_validator(mode="after")
    def check_rubric(self):
        if len(set(self.expected_document_ids)) != len(self.expected_document_ids):
            raise ValueError("duplicate expected document id")
        if self.expected_status == "answered":
            if (
                not self.expected_document_ids
                or not self.required_facts
                or self.review_reason
            ):
                raise ValueError(
                    "answers require documents and facts, not a review reason"
                )
        elif (
            self.expected_document_ids or self.required_facts or not self.review_reason
        ):
            raise ValueError("handoffs require a reason, not documents or answer facts")
        return self


def load_answer_cases(path: Path, document_ids: set[str]) -> list[AnswerCase]:
    cases = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                case = AnswerCase.model_validate_json(line, strict=True)
            except ValidationError as exc:
                first = exc.errors(include_input=False)[0]
                field = ".".join(map(str, first["loc"])) or "row"
                raise EvaluationDataError(
                    f"{path}:{number}: {field}: {first['msg']}"
                ) from exc
            if case.id in seen:
                raise EvaluationDataError(
                    f"{path}:{number}: duplicate case id {case.id}"
                )
            unknown = set(case.expected_document_ids) - document_ids
            if unknown:
                raise EvaluationDataError(
                    f"{path}:{number}: unknown document ids: {sorted(unknown)}"
                )
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise EvaluationDataError(f"{path}: expected at least one case")
    return cases


def _run_baseline(corpus: list[EvaluationDocument], cases: list[AnswerCase]) -> dict:
    api_key, secret = token_hex(32), token_hex(32)
    headers = {"X-API-Key": api_key}
    rows = []
    # The CLI imports the app inside a disposable cwd, with no local .env or
    # inherited provider/storage settings. It uses the actual app defaults.
    with (
        TemporaryDirectory(prefix="supportops-answer-eval-") as directory,
        chdir(directory),
        patch.dict(
            os.environ, {"API_KEY": api_key, "WEBHOOK_SECRET": secret}, clear=True
        ),
    ):
        from app.main import app

        with TestClient(app, headers=headers) as client:
            document_ids = {}
            for document in corpus:
                response = client.post(
                    "/documents",
                    json={
                        "title": document.title,
                        "content": document.content,
                        "source": document.source,
                        "metadata": document.metadata,
                    },
                )
                response.raise_for_status()
                document_ids[response.json()["id"]] = document.id
            for case in cases:
                body = json.dumps(
                    {"ticket_id": case.id, "message": case.question}
                ).encode()
                signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
                response = client.post(
                    "/webhooks/support",
                    content=body,
                    headers={
                        "X-Signature-256": f"sha256={signature}",
                        "Idempotency-Key": case.id,
                    },
                )
                result = WebhookResponse.model_validate(
                    response.raise_for_status().json()
                )
                # The webhook exposes the decision but not citations. Query separately
                # for diagnostic evidence using the same deterministic default provider.
                response = client.post(
                    "/query", json={"question": case.question, "top_k": 4}
                )
                query = QueryResponse.model_validate(response.raise_for_status().json())
                if result.confidence != query.confidence or (
                    result.status == "answered" and result.answer != query.answer
                ):
                    raise RuntimeError(f"{case.id}: query and webhook results disagree")
                chunks = {
                    chunk.chunk_id: chunk.text for chunk in query.retrieved_chunks
                }
                rows.append(
                    {
                        **case.model_dump(),
                        "status": result.status,
                        "routing_correct": result.status == case.expected_status,
                        "confidence": result.confidence,
                        "answer": result.answer,
                        "evidence": [
                            {
                                "document_id": document_ids[citation.document_id],
                                "source": citation.source,
                                "text": chunks[citation.chunk_id],
                            }
                            for citation in query.citations
                        ],
                    }
                )
            settings = app.state.settings
    return {
        "answer_provider": settings.answer_provider.value,
        "embedding_backend": settings.embedding_backend.value,
        "confidence_threshold": settings.low_confidence_threshold,
        "case_count": len(rows),
        "routing_correct": sum(row["routing_correct"] for row in rows),
        "expected_handoffs": sum(
            row["expected_status"] == "human_review" for row in rows
        ),
        "missed_handoffs": sum(
            row["expected_status"] == "human_review" and row["status"] == "answered"
            for row in rows
        ),
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the isolated SupportOps answer baseline."
    )
    parser.add_argument("--corpus", type=Path, default=Path("evaluation/corpus.jsonl"))
    parser.add_argument(
        "--cases", type=Path, default=Path("evaluation/answer_routing_cases.jsonl")
    )
    args = parser.parse_args()
    try:
        corpus = load_corpus(args.corpus)
        cases = load_answer_cases(args.cases, {document.id for document in corpus})
        report = _run_baseline(corpus, cases)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
