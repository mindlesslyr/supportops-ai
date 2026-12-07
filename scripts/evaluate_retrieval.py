import argparse
import json
import sys
from pathlib import Path

from app.config import EmbeddingBackend
from app.retrieval_evaluation import (
    EvaluationDataError,
    EvaluationRuntimeError,
    evaluate_retrieval,
    load_cases,
    load_corpus,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate SupportOps retrieval against versioned JSONL cases."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--embedding-backend",
        choices=[backend.value for backend in EmbeddingBackend],
        default=EmbeddingBackend.HASH.value,
    )
    parser.add_argument("--dimensions", type=int, default=384, help="Hash vector size.")
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        corpus = load_corpus(args.corpus)
        cases = load_cases(args.cases, {document.id for document in corpus})
        report = evaluate_retrieval(
            corpus,
            cases,
            args.top_k,
            dimensions=args.dimensions,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_backend=EmbeddingBackend(args.embedding_backend),
        )
    except (EvaluationDataError, EvaluationRuntimeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
