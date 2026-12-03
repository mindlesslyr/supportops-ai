import json
from pathlib import Path

import pytest

from app.retrieval_evaluation import (
    EvaluationCase,
    EvaluationDataError,
    EvaluationDocument,
    EvaluationRuntimeError,
    evaluate_retrieval,
    load_cases,
    load_corpus,
    score_rankings,
)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_load_corpus_preserves_order_and_applies_defaults(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "refunds",
                "title": "Refund policy",
                "content": "Refunds are available within 30 days.",
            },
            {
                "id": "passwords",
                "title": "Password reset",
                "content": "Reset passwords from account security settings.",
                "source": "kb://passwords",
                "metadata": {"team": "identity"},
            },
        ],
    )

    assert load_corpus(path) == [
        EvaluationDocument(
            id="refunds",
            title="Refund policy",
            content="Refunds are available within 30 days.",
            source="manual",
            metadata={},
        ),
        EvaluationDocument(
            id="passwords",
            title="Password reset",
            content="Reset passwords from account security settings.",
            source="kb://passwords",
            metadata={"team": "identity"},
        ),
    ]


def test_load_corpus_reports_malformed_json_with_source_and_line(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"id":"ok","title":"Ok","content":"Valid"}\n{broken\n', encoding="utf-8")

    with pytest.raises(
        EvaluationDataError,
        match=r"corpus\.jsonl:2: malformed JSON",
    ):
        load_corpus(path)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (["not", "an", "object"], "row must be a JSON object"),
        ({"title": "Missing ID", "content": "x"}, "id is required"),
        ({"id": " ", "title": "Blank ID", "content": "x"}, "id must be a non-blank string"),
        ({"id": "x", "title": 3, "content": "x"}, "title must be a non-blank string"),
        ({"id": "x", "title": "X", "content": "x", "source": []}, "source must be a non-blank string"),
        ({"id": "x", "title": "X", "content": "x", "metadata": []}, "metadata must be a JSON object"),
    ],
)
def test_load_corpus_rejects_invalid_rows(tmp_path, row, message):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, [row])

    with pytest.raises(EvaluationDataError, match=message):
        load_corpus(path)


def test_load_corpus_rejects_empty_and_duplicate_ids(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="corpus must contain at least one document"):
        load_corpus(empty)

    duplicate = tmp_path / "duplicate.jsonl"
    write_jsonl(
        duplicate,
        [
            {"id": "refunds", "title": "Refunds", "content": "First"},
            {"id": "refunds", "title": "Refunds again", "content": "Second"},
        ],
    )
    with pytest.raises(EvaluationDataError, match="duplicate document id 'refunds'"):
        load_corpus(duplicate)


def test_load_cases_preserves_order_and_validates_document_references(tmp_path):
    path = tmp_path / "cases.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "refund-window",
                "question": "How long do I have to request a refund?",
                "expected_document_ids": ["refunds"],
            },
            {
                "id": "password-reset",
                "question": "Where can I reset my password?",
                "expected_document_ids": ["passwords", "account-security"],
            },
        ],
    )

    assert load_cases(path, {"refunds", "passwords", "account-security"}) == [
        EvaluationCase(
            id="refund-window",
            question="How long do I have to request a refund?",
            expected_document_ids=("refunds",),
        ),
        EvaluationCase(
            id="password-reset",
            question="Where can I reset my password?",
            expected_document_ids=("passwords", "account-security"),
        ),
    ]

    unknown = tmp_path / "unknown.jsonl"
    write_jsonl(
        unknown,
        [
            {
                "id": "unknown-doc",
                "question": "Question",
                "expected_document_ids": ["missing"],
            }
        ],
    )
    with pytest.raises(EvaluationDataError, match="unknown document id 'missing'"):
        load_cases(unknown, {"refunds"})


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (["not", "an", "object"], "row must be a JSON object"),
        ({"question": "Q", "expected_document_ids": ["doc"]}, "id is required"),
        ({"id": "case", "question": 1, "expected_document_ids": ["doc"]}, "question must be a non-blank string"),
        ({"id": "case", "question": "Q", "expected_document_ids": "doc"}, "expected_document_ids must be a non-empty list"),
        ({"id": "case", "question": "Q", "expected_document_ids": []}, "expected_document_ids must be a non-empty list"),
        ({"id": "case", "question": "Q", "expected_document_ids": [1]}, "expected_document_ids must be a non-empty list"),
    ],
)
def test_load_cases_rejects_invalid_rows(tmp_path, row, message):
    path = tmp_path / "cases.jsonl"
    write_jsonl(path, [row])

    with pytest.raises(EvaluationDataError, match=message):
        load_cases(path, {"doc"})


def test_load_cases_rejects_empty_duplicate_case_and_expected_ids(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="cases must contain at least one evaluation case"):
        load_cases(empty, {"doc"})

    duplicates = tmp_path / "duplicates.jsonl"
    write_jsonl(
        duplicates,
        [
            {"id": "case", "question": "First", "expected_document_ids": ["doc"]},
            {"id": "case", "question": "Second", "expected_document_ids": ["doc"]},
        ],
    )
    with pytest.raises(EvaluationDataError, match="duplicate case id 'case'"):
        load_cases(duplicates, {"doc"})

    duplicate_expected = tmp_path / "duplicate-expected.jsonl"
    write_jsonl(
        duplicate_expected,
        [{"id": "case", "question": "Q", "expected_document_ids": ["doc", "doc"]}],
    )
    with pytest.raises(EvaluationDataError, match="duplicate expected document id 'doc'"):
        load_cases(duplicate_expected, {"doc"})


def test_score_rankings_reports_hit_rate_recall_and_mrr_in_case_order():
    cases = [
        EvaluationCase("first", "Q1", ("a",)),
        EvaluationCase("second", "Q2", ("b", "c")),
        EvaluationCase("third", "Q3", ("d",)),
    ]

    report = score_rankings(
        cases,
        {
            "first": ["x", "a", "a"],
            "second": ["c", "z"],
            "third": ["x", "y"],
        },
        top_k=2,
    )

    assert report == {
        "case_count": 3,
        "top_k": 2,
        "hit_rate": 0.6667,
        "recall_at_k": 0.5,
        "mean_reciprocal_rank": 0.5,
        "cases": [
            {
                "id": "first",
                "expected_document_ids": ["a"],
                "retrieved_document_ids": ["x", "a"],
                "hit": True,
                "recall": 1.0,
                "reciprocal_rank": 0.5,
            },
            {
                "id": "second",
                "expected_document_ids": ["b", "c"],
                "retrieved_document_ids": ["c", "z"],
                "hit": True,
                "recall": 0.5,
                "reciprocal_rank": 1.0,
            },
            {
                "id": "third",
                "expected_document_ids": ["d"],
                "retrieved_document_ids": ["x", "y"],
                "hit": False,
                "recall": 0.0,
                "reciprocal_rank": 0.0,
            },
        ],
    }


def test_score_rankings_validates_public_inputs():
    case = EvaluationCase("case", "Q", ("doc",))

    with pytest.raises(EvaluationDataError, match="at least one evaluation case"):
        score_rankings([], {}, 1)
    for invalid_top_k in (True, 0, -1):
        with pytest.raises(EvaluationDataError, match="top_k must be a positive integer"):
            score_rankings([case], {"case": ["doc"]}, invalid_top_k)
    with pytest.raises(EvaluationDataError, match="missing rankings for case ids: case"):
        score_rankings([case], {}, 1)
    with pytest.raises(EvaluationDataError, match="unexpected rankings for case ids: extra"):
        score_rankings([case], {"case": ["doc"], "extra": ["doc"]}, 1)
    with pytest.raises(EvaluationDataError, match="duplicate case id 'case'"):
        score_rankings([case, case], {"case": ["doc"]}, 1)
    with pytest.raises(EvaluationDataError, match="at least one expected document id"):
        score_rankings([EvaluationCase("empty", "Q", ())], {"empty": []}, 1)
    with pytest.raises(EvaluationDataError, match="duplicate expected document id 'doc'"):
        score_rankings(
            [EvaluationCase("duplicate", "Q", ("doc", "doc"))],
            {"duplicate": ["doc"]},
            1,
        )


@pytest.mark.parametrize(
    ("ranking", "message"),
    [
        (1, "ranking for case 'case' must be a list"),
        (["doc", " "], "ranking document id must be a non-blank string"),
        (["doc", None], "ranking document id must be a non-blank string"),
        (["doc", []], "ranking document id must be a non-blank string"),
    ],
)
def test_score_rankings_rejects_invalid_ranking_values(ranking, message):
    case = EvaluationCase("case", "Q", ("doc",))

    with pytest.raises(EvaluationDataError, match=message):
        score_rankings([case], {"case": ranking}, 2)


def test_evaluate_retrieval_uses_real_vector_search_and_is_corpus_order_invariant():
    corpus = [
        EvaluationDocument(
            "refunds",
            "Refund policy",
            "refund purchase return policy thirty days money back",
            "kb://refunds",
            {},
        ),
        EvaluationDocument(
            "passwords",
            "Password reset",
            "password reset account security settings credentials login",
            "kb://passwords",
            {},
        ),
        EvaluationDocument(
            "shipping",
            "Shipping tracking",
            "shipping delivery tracking carrier parcel status",
            "kb://shipping",
            {},
        ),
    ]
    cases = [
        EvaluationCase("reset", "reset password in security settings", ("passwords",)),
        EvaluationCase("refund", "return purchase for money back refund", ("refunds",)),
        EvaluationCase("track", "track shipping parcel delivery", ("shipping",)),
    ]

    first = evaluate_retrieval(corpus, cases, top_k=2, dimensions=384)
    reversed_order = evaluate_retrieval(
        list(reversed(corpus)), cases, top_k=2, dimensions=384
    )

    assert first == reversed_order
    assert first["hit_rate"] == 1.0
    assert first["mean_reciprocal_rank"] == 1.0
    assert [item["id"] for item in first["cases"]] == ["reset", "refund", "track"]
    assert [item["retrieved_document_ids"][0] for item in first["cases"]] == [
        "passwords",
        "refunds",
        "shipping",
    ]


def test_evaluate_retrieval_breaks_equal_and_zero_overlap_ties_by_document_id():
    corpus = [
        EvaluationDocument("beta", "Beta", "same repeated terms", "manual", {}),
        EvaluationDocument("alpha", "Alpha", "same repeated terms", "manual", {}),
    ]
    cases = [
        EvaluationCase("equal", "same repeated terms", ("alpha",)),
        EvaluationCase("zero", "unseen vocabulary", ("alpha",)),
    ]

    expected = evaluate_retrieval(corpus, cases, top_k=2, chunk_size=1, chunk_overlap=0)
    reversed_order = evaluate_retrieval(
        list(reversed(corpus)),
        cases,
        top_k=2,
        chunk_size=1,
        chunk_overlap=0,
    )

    assert expected == reversed_order
    assert [item["retrieved_document_ids"] for item in expected["cases"]] == [
        ["alpha", "beta"],
        ["alpha", "beta"],
    ]


def test_versioned_sample_retrieves_every_intended_document_at_top_one():
    root = Path(__file__).resolve().parents[1]
    corpus = load_corpus(root / "evaluation/corpus.jsonl")
    cases = load_cases(
        root / "evaluation/cases.jsonl",
        {document.id for document in corpus},
    )

    report = evaluate_retrieval(corpus, cases, top_k=1)

    assert report["hit_rate"] == 1.0
    assert report["recall_at_k"] == 1.0
    assert report["mean_reciprocal_rank"] == 1.0
    for case in report["cases"]:
        assert case["retrieved_document_ids"] == case["expected_document_ids"]


def test_evaluate_retrieval_validates_directly_constructed_inputs():
    document = EvaluationDocument("doc", "Doc", "unique retrieval text", "manual", {})
    case = EvaluationCase("case", "unique retrieval text", ("doc",))

    with pytest.raises(EvaluationDataError, match="duplicate document id 'doc'"):
        evaluate_retrieval([document, document], [case], 1)
    with pytest.raises(EvaluationDataError, match="duplicate case id 'case'"):
        evaluate_retrieval([document], [case, case], 1)
    with pytest.raises(EvaluationDataError, match="at least one expected document id"):
        evaluate_retrieval(
            [document], [EvaluationCase("empty", "Question", ())], 1
        )
    with pytest.raises(EvaluationDataError, match="unknown document id 'missing'"):
        evaluate_retrieval(
            [document], [EvaluationCase("unknown", "Question", ("missing",))], 1
        )


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (EvaluationDocument([], "Title", "Content", "manual", {}), "document id must be a non-blank string"),
        (EvaluationDocument(" ", "Title", "Content", "manual", {}), "document id must be a non-blank string"),
        (EvaluationDocument("doc", " ", "Content", "manual", {}), "document title must be a non-blank string"),
        (EvaluationDocument("doc", "Title", " ", "manual", {}), "document content must be a non-blank string"),
        (EvaluationDocument("doc", "Title", "Content", [], {}), "document source must be a non-blank string"),
        (EvaluationDocument("doc", "Title", "Content", "manual", []), "document metadata must be a JSON object"),
    ],
)
def test_evaluate_retrieval_rejects_invalid_direct_documents(document, message):
    case = EvaluationCase("case", "Question", ("doc",))

    with pytest.raises(EvaluationDataError, match=message):
        evaluate_retrieval([document], [case], 1)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (EvaluationCase([], "Question", ("doc",)), "case id must be a non-blank string"),
        (EvaluationCase("case", " ", ("doc",)), "case question must be a non-blank string"),
        (EvaluationCase("case", "Question", ["doc"]), "expected document ids must be a tuple"),
        (EvaluationCase("case", "Question", (None,)), "expected document id must be a non-blank string"),
    ],
)
def test_evaluate_retrieval_rejects_invalid_direct_cases(case, message):
    document = EvaluationDocument("doc", "Title", "Content", "manual", {})

    with pytest.raises(EvaluationDataError, match=message):
        evaluate_retrieval([document], [case], 1)


def test_evaluate_retrieval_wraps_vector_backend_failures(monkeypatch):
    document = EvaluationDocument("doc", "Title", "Content", "manual", {})
    case = EvaluationCase("case", "Question", ("doc",))

    def fail_store(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr("app.retrieval_evaluation.VectorStore", fail_store)

    with pytest.raises(EvaluationRuntimeError, match="Qdrant unavailable"):
        evaluate_retrieval([document], [case], 1)


def test_evaluate_retrieval_closes_client_when_backend_initialization_fails(monkeypatch):
    document = EvaluationDocument("doc", "Title", "Content", "manual", {})
    case = EvaluationCase("case", "Question", ("doc",))

    class FakeClient:
        closed = False

        def close(self):
            self.closed = True

    client = FakeClient()
    monkeypatch.setattr("app.retrieval_evaluation.QdrantClient", lambda **kwargs: client)
    monkeypatch.setattr(
        "app.retrieval_evaluation.VectorStore",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Qdrant unavailable")),
    )

    with pytest.raises(EvaluationRuntimeError, match="Qdrant unavailable"):
        evaluate_retrieval([document], [case], 1)

    assert client.closed is True


def test_direct_inputs_reject_surrounding_identifier_whitespace():
    document = EvaluationDocument("doc", "Title", "Content", "manual", {})
    case = EvaluationCase("case", "Question", ("doc",))

    with pytest.raises(EvaluationDataError, match="document id must not contain surrounding whitespace"):
        evaluate_retrieval(
            [EvaluationDocument(" doc ", "Title", "Content", "manual", {})],
            [case],
            1,
        )
    with pytest.raises(EvaluationDataError, match="case id must not contain surrounding whitespace"):
        evaluate_retrieval(
            [document],
            [EvaluationCase(" case ", "Question", ("doc",))],
            1,
        )
    with pytest.raises(
        EvaluationDataError,
        match="expected document id must not contain surrounding whitespace",
    ):
        evaluate_retrieval(
            [document],
            [EvaluationCase("case", "Question", (" doc ",))],
            1,
        )
    with pytest.raises(
        EvaluationDataError,
        match="ranking document id must not contain surrounding whitespace",
    ):
        score_rankings([case], {"case": [" doc "]}, 1)
    with pytest.raises(
        EvaluationDataError,
        match="ranking case id must not contain surrounding whitespace",
    ):
        score_rankings([case], {" case ": ["doc"]}, 1)


def test_public_apis_reject_wrong_element_types_with_domain_errors():
    document = EvaluationDocument("doc", "Title", "Content", "manual", {})
    case = EvaluationCase("case", "Question", ("doc",))

    with pytest.raises(
        EvaluationDataError, match="corpus entries must be EvaluationDocument instances"
    ):
        evaluate_retrieval([{"id": "doc"}], [case], 1)
    with pytest.raises(
        EvaluationDataError, match="case entries must be EvaluationCase instances"
    ):
        evaluate_retrieval([document], [{"id": "case"}], 1)
    with pytest.raises(
        EvaluationDataError, match="case entries must be EvaluationCase instances"
    ):
        score_rankings([{"id": "case"}], {"case": ["doc"]}, 1)


def test_cleanup_failure_does_not_mask_primary_backend_failure(monkeypatch):
    document = EvaluationDocument("doc", "Title", "Content", "manual", {})
    case = EvaluationCase("case", "Question", ("doc",))

    class FailingCloseClient:
        def close(self):
            raise RuntimeError("close failed")

    monkeypatch.setattr(
        "app.retrieval_evaluation.QdrantClient",
        lambda **kwargs: FailingCloseClient(),
    )
    monkeypatch.setattr(
        "app.retrieval_evaluation.VectorStore",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("primary failure")),
    )

    with pytest.raises(EvaluationRuntimeError, match="primary failure") as exc_info:
        evaluate_retrieval([document], [case], 1)

    assert "close failed" not in str(exc_info.value)
