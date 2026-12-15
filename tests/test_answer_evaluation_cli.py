import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("malformed", [None, "{", "[]", '{"id": 123}'])
def test_answer_eval_cli(tmp_path, malformed):
    cases = Path("evaluation/answer_routing_cases.jsonl")
    if malformed is not None:
        cases = tmp_path / "bad.jsonl"
        cases.write_text(malformed + "\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "scripts.evaluate_answers", "--cases", str(cases)],
        capture_output=True,
        text=True,
        check=False,
    )
    if malformed is not None:
        assert run.returncode == 2, run.stderr
        assert f"{cases}:1:" in run.stderr
        assert "Traceback" not in run.stderr
        return

    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    rows = {row["id"]: row for row in report["cases"]}
    expected_ids = {json.loads(line)["id"] for line in cases.read_text().splitlines()}
    assert len(report["cases"]) == len(rows) == report["case_count"] == 12
    assert rows.keys() == expected_ids
    handoffs = [
        row for row in rows.values() if row["expected_status"] == "human_review"
    ]
    assert report["expected_handoffs"] == len(handoffs) == 6
    assert report["missed_handoffs"] == sum(
        row["status"] == "answered" for row in handoffs
    )
    invoice = rows["invoice-not-refund"]
    assert invoice["status"] == "answered"
    assert "billing history" in invoice["answer"]
    assert any(
        item["document_id"] == "invoice-download" for item in invoice["evidence"]
    )
