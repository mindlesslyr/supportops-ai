import json
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from app.config import DEFAULT_FASTEMBED_MODEL, EmbeddingBackend
from app.rag.chunking import chunk_text
from app.rag.embeddings import FastEmbedProvider, HashEmbeddingProvider
from app.rag.vector_store import VectorStore


class EvaluationDataError(ValueError):
    pass


class EvaluationRuntimeError(RuntimeError):
    pass


def _nonblank_string(row: dict[str, Any], field: str, *, default: str | None = None) -> str:
    if field not in row:
        if default is not None:
            return default
        raise EvaluationDataError(f"{field} is required")
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise EvaluationDataError(f"{field} must be a non-blank string")
    return value.strip()


def _require_nonblank_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationDataError(f"{label} must be a non-blank string")
    stripped = value.strip()
    if value != stripped:
        raise EvaluationDataError(
            f"{label} must not contain surrounding whitespace"
        )
    return stripped


@dataclass(frozen=True)
class EvaluationDocument:
    id: str
    title: str
    content: str
    source: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    expected_document_ids: tuple[str, ...]


def _validate_documents(corpus: list[EvaluationDocument]) -> set[str]:
    if not corpus:
        raise EvaluationDataError("evaluation corpus must contain at least one document")
    document_ids: set[str] = set()
    for document in corpus:
        if not isinstance(document, EvaluationDocument):
            raise EvaluationDataError(
                "corpus entries must be EvaluationDocument instances"
            )
        document_id = _require_nonblank_string(document.id, "document id")
        _require_nonblank_string(document.title, "document title")
        _require_nonblank_string(document.content, "document content")
        _require_nonblank_string(document.source, "document source")
        if not isinstance(document.metadata, dict):
            raise EvaluationDataError("document metadata must be a JSON object")
        try:
            json.dumps(document.metadata, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise EvaluationDataError(
                "document metadata must be JSON serializable"
            ) from exc
        if document_id in document_ids:
            raise EvaluationDataError(f"duplicate document id '{document_id}'")
        document_ids.add(document_id)
    return document_ids


def _validate_cases(
    cases: list[EvaluationCase], document_ids: set[str] | None = None
) -> set[str]:
    if not cases:
        raise EvaluationDataError("evaluation requires at least one case")
    case_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, EvaluationCase):
            raise EvaluationDataError(
                "case entries must be EvaluationCase instances"
            )
        case_id = _require_nonblank_string(case.id, "case id")
        _require_nonblank_string(case.question, "case question")
        if not isinstance(case.expected_document_ids, tuple):
            raise EvaluationDataError("expected document ids must be a tuple")
        if not case.expected_document_ids:
            raise EvaluationDataError(
                f"case '{case_id}' must include at least one expected document id"
            )
        if case_id in case_ids:
            raise EvaluationDataError(f"duplicate case id '{case_id}'")
        case_ids.add(case_id)
        expected_seen: set[str] = set()
        for raw_document_id in case.expected_document_ids:
            expected_id = _require_nonblank_string(
                raw_document_id, "expected document id"
            )
            if expected_id in expected_seen:
                raise EvaluationDataError(
                    f"case '{case_id}' has duplicate expected document id '{expected_id}'"
                )
            expected_seen.add(expected_id)
            if document_ids is not None and expected_id not in document_ids:
                raise EvaluationDataError(
                    f"case '{case_id}' references unknown document id '{expected_id}'"
                )
    return case_ids


def load_corpus(path: Path) -> list[EvaluationDocument]:
    documents = []
    document_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationDataError(
                    f"{path}:{line_number}: malformed JSON"
                ) from exc
            if not isinstance(row, dict):
                raise EvaluationDataError(
                    f"{path}:{line_number}: row must be a JSON object"
                )
            try:
                metadata = row.get("metadata", {})
                if not isinstance(metadata, dict):
                    raise EvaluationDataError("metadata must be a JSON object")
                document = EvaluationDocument(
                    id=_nonblank_string(row, "id"),
                    title=_nonblank_string(row, "title"),
                    content=_nonblank_string(row, "content"),
                    source=_nonblank_string(row, "source", default="manual"),
                    metadata=metadata,
                )
            except EvaluationDataError as exc:
                raise EvaluationDataError(f"{path}:{line_number}: {exc}") from exc
            if document.id in document_ids:
                raise EvaluationDataError(
                    f"{path}:{line_number}: duplicate document id '{document.id}'"
                )
            document_ids.add(document.id)
            documents.append(document)
    if not documents:
        raise EvaluationDataError(f"{path}: corpus must contain at least one document")
    return documents


def load_cases(path: Path, document_ids: set[str]) -> list[EvaluationCase]:
    cases = []
    case_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationDataError(
                    f"{path}:{line_number}: malformed JSON"
                ) from exc
            if not isinstance(row, dict):
                raise EvaluationDataError(
                    f"{path}:{line_number}: row must be a JSON object"
                )
            try:
                expected = row.get("expected_document_ids")
                if not isinstance(expected, list) or not expected:
                    raise EvaluationDataError(
                        "expected_document_ids must be a non-empty list of document IDs"
                    )
                if any(not isinstance(item, str) or not item.strip() for item in expected):
                    raise EvaluationDataError(
                        "expected_document_ids must be a non-empty list of document IDs"
                    )
                normalized = tuple(item.strip() for item in expected)
                seen_expected: set[str] = set()
                for document_id in normalized:
                    if document_id in seen_expected:
                        raise EvaluationDataError(
                            f"duplicate expected document id '{document_id}'"
                        )
                    seen_expected.add(document_id)
                case = EvaluationCase(
                    id=_nonblank_string(row, "id"),
                    question=_nonblank_string(row, "question"),
                    expected_document_ids=normalized,
                )
                for document_id in normalized:
                    if document_id not in document_ids:
                        raise EvaluationDataError(
                            f"unknown document id '{document_id}'"
                        )
            except EvaluationDataError as exc:
                raise EvaluationDataError(f"{path}:{line_number}: {exc}") from exc
            if case.id in case_ids:
                raise EvaluationDataError(
                    f"{path}:{line_number}: duplicate case id '{case.id}'"
                )
            case_ids.add(case.id)
            cases.append(case)
    if not cases:
        raise EvaluationDataError(
            f"{path}: cases must contain at least one evaluation case"
        )
    return cases


def score_rankings(
    cases: list[EvaluationCase], rankings: dict[str, list[str]], top_k: int
) -> dict[str, Any]:
    if not cases:
        raise EvaluationDataError("score_rankings requires at least one evaluation case")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise EvaluationDataError("top_k must be a positive integer")
    case_ids = _validate_cases(cases)
    if not isinstance(rankings, dict):
        raise EvaluationDataError("rankings must be a mapping of case IDs to lists")
    for ranking_case_id, ranking in rankings.items():
        _require_nonblank_string(ranking_case_id, "ranking case id")
        if not isinstance(ranking, list):
            raise EvaluationDataError(
                f"ranking for case '{ranking_case_id}' must be a list"
            )
        for document_id in ranking:
            _require_nonblank_string(document_id, "ranking document id")
    missing = sorted(case_ids.difference(rankings))
    if missing:
        raise EvaluationDataError(f"missing rankings for case ids: {', '.join(missing)}")
    extra = sorted(set(rankings).difference(case_ids))
    if extra:
        raise EvaluationDataError(f"unexpected rankings for case ids: {', '.join(extra)}")
    scored_cases = []
    total_hits = 0
    total_recall = 0.0
    total_reciprocal_rank = 0.0
    for case in cases:
        retrieved = []
        seen: set[str] = set()
        for document_id in rankings[case.id]:
            if document_id not in seen:
                retrieved.append(document_id)
                seen.add(document_id)
            if len(retrieved) == top_k:
                break
        expected = set(case.expected_document_ids)
        matched = expected.intersection(retrieved)
        hit = bool(matched)
        recall = len(matched) / len(expected)
        reciprocal_rank = next(
            (
                1.0 / rank
                for rank, document_id in enumerate(retrieved, start=1)
                if document_id in expected
            ),
            0.0,
        )
        total_hits += int(hit)
        total_recall += recall
        total_reciprocal_rank += reciprocal_rank
        scored_cases.append(
            {
                "id": case.id,
                "expected_document_ids": list(case.expected_document_ids),
                "retrieved_document_ids": retrieved,
                "hit": hit,
                "recall": round(recall, 4),
                "reciprocal_rank": round(reciprocal_rank, 4),
            }
        )
    count = len(cases)
    return {
        "case_count": count,
        "top_k": top_k,
        "hit_rate": round(total_hits / count, 4),
        "recall_at_k": round(total_recall / count, 4),
        "mean_reciprocal_rank": round(total_reciprocal_rank / count, 4),
        "cases": scored_cases,
    }


def evaluate_retrieval(
    corpus: list[EvaluationDocument],
    cases: list[EvaluationCase],
    top_k: int,
    *,
    dimensions: int = 384,
    chunk_size: int = 120,
    chunk_overlap: int = 20,
    embedding_backend: EmbeddingBackend = EmbeddingBackend.HASH,
) -> dict[str, Any]:
    if embedding_backend not in (EmbeddingBackend.HASH, EmbeddingBackend.FASTEMBED):
        raise EvaluationDataError("embedding_backend must be hash or fastembed")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise EvaluationDataError("top_k must be a positive integer")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
        raise EvaluationDataError("dimensions must be a positive integer")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise EvaluationDataError("chunk_size must be a positive integer")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise EvaluationDataError(
            "chunk_overlap must be a non-negative integer smaller than chunk_size"
        )

    document_ids = _validate_documents(corpus)
    _validate_cases(cases, document_ids)

    rankings: dict[str, list[str]] = {}
    try:
        embeddings = (
            FastEmbedProvider(DEFAULT_FASTEMBED_MODEL)
            if embedding_backend == EmbeddingBackend.FASTEMBED
            else HashEmbeddingProvider(dimensions)
        )
        with tempfile.TemporaryDirectory(prefix="supportops-eval-") as directory:
            client = QdrantClient(path=str(Path(directory) / "qdrant"))
            try:
                vectors = VectorStore(client, "retrieval_evaluation", embeddings)
                total_chunks = 0
                for document in sorted(corpus, key=lambda item: item.id):
                    chunks = chunk_text(document.content, chunk_size, chunk_overlap)
                    chunk_ids = [
                        str(
                            uuid.uuid5(
                                uuid.NAMESPACE_URL,
                                f"supportops-evaluation:{document.id}:{chunk.index}",
                            )
                        )
                        for chunk in chunks
                    ]
                    vectors.add_chunks(
                        document.id,
                        document.title,
                        document.source,
                        document.metadata,
                        [chunk.text for chunk in chunks],
                        chunk_ids=chunk_ids,
                    )
                    total_chunks += len(chunks)

                for case in cases:
                    retrieved_chunks = vectors.search(case.question, total_chunks)
                    retrieved_chunks.sort(
                        key=lambda chunk: (
                            -chunk.score,
                            chunk.document_id,
                            chunk.chunk_id,
                        )
                    )
                    rankings[case.id] = [
                        chunk.document_id for chunk in retrieved_chunks
                    ]
            except Exception as primary_exc:
                try:
                    client.close()
                except Exception as close_exc:  # noqa: BLE001 - preserve primary failure
                    primary_exc.add_note(f"Qdrant client close also failed: {close_exc}")
                raise
            else:
                client.close()
    except EvaluationDataError:
        raise
    except Exception as exc:
        raise EvaluationRuntimeError(f"retrieval evaluation failed: {exc}") from exc

    return score_rankings(cases, rankings, top_k)
