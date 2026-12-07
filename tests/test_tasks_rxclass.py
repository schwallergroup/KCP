"""Fair rxclass task drafts and validator."""

from __future__ import annotations

from pathlib import Path

from kcp.datasets.rxclass import draft_rxclass_tasks
from kcp.datasets.validate import fairness_errors, validate_task_suite

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rxclass"


def _drafts(n: int = 40) -> list[dict]:
    return draft_rxclass_tasks(
        taxonomy_path=FIXTURE / "taxonomy.json",
        templates_path=FIXTURE / "class_to_templates.json",
        granularity_paths=[FIXTURE / "granularity_examples.json"],
        n=n,
    )


def test_drafts_have_no_codes_and_both_f2() -> None:
    rows = _drafts()
    assert rows
    families = {str(r.get("family") or "") for r in rows}
    assert "f1" in families
    assert "f2-yes" in families
    assert "f2-no" in families
    errors = validate_task_suite(rows, fair_questions=True)
    assert errors == [], errors
    for row in rows:
        q = str(row.get("question") or "")
        assert "1.3.5.80" not in q
        assert "taxonomy" not in q.lower()
        assert "ontology" not in q.lower()
        assert "cartridge" not in q.lower()
        assert "cond:" not in q
        expect = row.get("expect") or {}
        assert "grounding_iris" not in expect


def test_fair_validator_rejects_iri_in_question() -> None:
    bad = {
        "id": "rxc_bad_iri",
        "question": "What is the label of https://kcp.dev/rxclass#C_1_3_5_80?",
        "expect": {"answer_contains": ["Heteroaryl Sulfoxide"]},
        "tags": ["lookup"],
    }
    errs = validate_task_suite([bad], fair_questions=True)
    assert any("fair-questions" in e for e in errs)
    assert fairness_errors(bad)
