import json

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
