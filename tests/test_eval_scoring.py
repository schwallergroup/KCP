"""Tests for strict typed scoring."""

from __future__ import annotations

import pytest

from kcp.eval.scoring import (
    DegenerateExpectationError,
    canonical_grounding_iri,
    canonicalize_smiles,
    score_expectation,
    score_task,
    validate_expect,
    word_boundary_match,
)


def test_word_boundary_rejects_o_in_prose() -> None:
    assert not word_boundary_match("Oxygen is common in organic chemistry", "O")
    assert word_boundary_match("answer: O done", "O")
    assert not word_boundary_match("Oxygen", "O")


def test_typographic_hyphen_does_not_lose_a_correct_name() -> None:
    """Models emit U+2011; ChEBI labels use ASCII. Same chemistry either way."""
    gold = "2-methylphenyl sulfate"
    assert word_boundary_match("the conjugate base is 2\u2011methylphenyl sulfate", gold)
    assert word_boundary_match("2\u2013methylphenyl sulfate anion", gold)
    assert word_boundary_match("2-methylphenyl sulfate", gold)


def test_greek_prefixes_match_spelled_out_gold() -> None:
    gold = "2-[(3alpha,7beta,12alpha-trihydroxy-24-oxo-5beta-cholan-24-yl)amino]ethanesulfonate"
    answer = (
        "the conjugate base is 2-[(3\u03b1,7\u03b2,12\u03b1-trihydroxy-24-oxo-"
        "5\u03b2-cholan-24-yl)amino]ethanesulfonate"
    )
    assert word_boundary_match(answer, gold)


def test_folding_does_not_make_distinct_chemicals_match() -> None:
    assert not word_boundary_match("the answer is sulfate", "sulfite")
    assert not word_boundary_match("2-methylphenyl sulfate", "3-methylphenyl sulfate")
    assert not word_boundary_match("alphabet soup", "alpha")


def test_canonical_smiles_aspirin_spellings() -> None:
    a = canonicalize_smiles("CC(=O)Oc1ccccc1C(=O)O")
    b = canonicalize_smiles("CC(Oc1ccccc1C(O)=O)=O")
    assert a is not None and b is not None
    assert a == b
    ok, _ = score_expectation(
        {"smiles_equals": ["CC(=O)Oc1ccccc1C(=O)O"]},
        answer="The structure is CC(Oc1ccccc1C(O)=O)=O",
        grounding_iris=[],
    )
    assert ok


def test_iri_in_prose_not_grounded() -> None:
    iri = "http://purl.obolibrary.org/obo/CHEBI_15377"
    ok, grounded = score_expectation(
        {"grounding_iris": [iri]},
        answer=f"See {iri} for water",
        grounding_iris=[],
    )
    assert not ok
    assert not grounded
    ok2, grounded2 = score_expectation(
        {"grounding_iris": [iri]},
        answer="water",
        grounding_iris=[iri],
    )
    assert ok2
    assert grounded2


def test_numeric_equals_tolerance() -> None:
    ok, _ = score_expectation(
        {"numeric_equals": {"value": 92.1, "tol": 0.05}},
        answer="boiling point is about 92.12 C",
        grounding_iris=[],
    )
    assert ok
    bad, _ = score_expectation(
        {"numeric_equals": {"value": 92.1, "tol": 0.01}},
        answer="boiling point is 95 C",
        grounding_iris=[],
    )
    assert not bad


def test_degenerate_expectation_raises_at_load() -> None:
    with pytest.raises(DegenerateExpectationError, match="bm_bad"):
        validate_expect({"answer_contains": ["O"]}, task_id="bm_bad")
    # Covered by smiles_equals is allowed for short needles in contains? Plan says
    # reject unless also covered by smiles_equals — contains still rejected if
    # short unless covered; smiles-only is fine.
    validate_expect({"smiles_equals": ["O"]}, task_id="ok")


def test_score_task_stores_answer() -> None:
    rec = score_task(
        {"id": "t1", "expect": {"answer_contains": ["helvene"]}, "tags": []},
        {"final_answer": "product is helvene", "grounding_iris": []},
    )
    assert rec.correct
    assert rec.extra["answer"] == "product is helvene"


def test_chemical_gold_not_failed_by_missing_iri() -> None:
    purl = "http://purl.obolibrary.org/obo/CHEBI_30089"
    ok, grounded = score_expectation(
        {"answer_contains": ["acetate"], "grounding_iris": [purl]},
        answer="The conjugate base is acetate.",
        grounding_iris=[],
    )
    assert ok
    assert not grounded


def test_chebi_short_id_matches_obo_purl() -> None:
    purl = "http://purl.obolibrary.org/obo/CHEBI_30089"
    assert canonical_grounding_iri("ChEBI:30089") == purl
    assert canonical_grounding_iri("CHEBI_30089") == purl
    assert canonical_grounding_iri(purl) == purl
    ok, grounded = score_expectation(
        {"answer_contains": ["acetate"], "grounding_iris": [purl]},
        answer="The conjugate base is acetate.",
        grounding_iris=["ChEBI:30089", "ChEBI:15366"],
    )
    assert ok
    assert grounded


def test_non_chebi_iri_still_exact() -> None:
    iri = "https://kcp.dev/textbook-chem#zorblidine"
    ok, grounded = score_expectation(
        {"grounding_iris": [iri]},
        answer="zorblidine",
        grounding_iris=["https://kcp.dev/textbook-chem#other"],
    )
    assert not ok
    assert not grounded
