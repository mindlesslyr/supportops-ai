import json
import sys
from array import array
from types import ModuleType

from app.rag.embeddings import HashEmbeddingProvider
from app.retrieval_evaluation import EvaluationRuntimeError
from scripts.evaluate_retrieval import main


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_cli_runs_retrieval_evaluation_and_prints_json(tmp_path, capsys):
    corpus = tmp_path / "corpus.jsonl"
    cases = tmp_path / "cases.jsonl"
    write_jsonl(
        corpus,
        [
            {
                "id": "refunds",
                "title": "Refund policy",
                "content": "refund return purchase money back within thirty days",
            },
            {
                "id": "passwords",
                "title": "Password reset",
                "content": "reset password account security settings login",
            },
        ],
    )
    write_jsonl(
        cases,
        [
            {
                "id": "refund-window",
                "question": "return purchase for refund money back",
                "expected_document_ids": ["refunds"],
            },
            {
                "id": "password-reset",
                "question": "reset password in account security settings",
                "expected_document_ids": ["passwords"],
            },
        ],
    )

    exit_code = main(
        [
            "--corpus",
            str(corpus),
            "--cases",
            str(cases),
            "--top-k",
            "1",
        ]
    )

    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["case_count"] == 2
    assert report["top_k"] == 1
    assert report["hit_rate"] == 1.0
    assert [case["id"] for case in report["cases"]] == [
        "refund-window",
        "password-reset",
    ]


def test_cli_can_use_fastembed_without_changing_the_hash_default(
    tmp_path, capsys, monkeypatch
):
    corpus = tmp_path / "corpus.jsonl"
    cases = tmp_path / "cases.jsonl"
    write_jsonl(corpus, [{"id": "doc", "title": "Refunds", "content": "Return policy"}])
    write_jsonl(
        cases, [{"id": "case", "question": "Return policy", "expected_document_ids": ["doc"]}]
    )

    # Keep the CLI test offline; only the model download/inference is replaced.
    models = []

    class LocalEmbedding:
        def __init__(self, model_name):
            models.append(model_name)

        def embed(self, texts):
            return [array("f", vector) for vector in HashEmbeddingProvider(8).embed(texts)]

    fastembed = ModuleType("fastembed")
    monkeypatch.setattr(fastembed, "TextEmbedding", LocalEmbedding, raising=False)
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    args = ["--corpus", str(corpus), "--cases", str(cases)]

    assert main(args) == 0
    assert models == []
    capsys.readouterr()

    assert main([*args, "--embedding-backend", "fastembed"]) == 0
    assert models == ["BAAI/bge-small-en-v1.5"]
    report = json.loads(capsys.readouterr().out)
    assert report["cases"][0]["retrieved_document_ids"] == ["doc"]


def test_cli_reports_input_errors_without_traceback(tmp_path, capsys):
    corpus = tmp_path / "corpus.jsonl"
    cases = tmp_path / "cases.jsonl"
    corpus.write_text("{broken\n", encoding="utf-8")
    cases.write_text("", encoding="utf-8")

    exit_code = main(["--corpus", str(corpus), "--cases", str(cases)])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "error:" in captured.err
    assert "corpus.jsonl:1: malformed JSON" in captured.err
    assert "Traceback" not in captured.err


def test_cli_reports_vector_backend_failures_without_traceback(
    tmp_path, capsys, monkeypatch
):
    corpus = tmp_path / "corpus.jsonl"
    cases = tmp_path / "cases.jsonl"
    write_jsonl(corpus, [{"id": "doc", "title": "Doc", "content": "Content"}])
    write_jsonl(
        cases,
        [{"id": "case", "question": "Question", "expected_document_ids": ["doc"]}],
    )

    def fail_evaluation(*args, **kwargs):
        raise EvaluationRuntimeError("Qdrant unavailable")

    monkeypatch.setattr("scripts.evaluate_retrieval.evaluate_retrieval", fail_evaluation)

    exit_code = main(["--corpus", str(corpus), "--cases", str(cases)])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err == "error: Qdrant unavailable\n"
    assert "Traceback" not in captured.err
