"""Multi-hop chemistry suites: witness depth, fairness, graders, generation.

Default-tier tests use the tiny chebi-acidbase / chebi-mini cartridges and small
synthetic stores. The rxclass-core suite (5MB graph) is exercised under `slow`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from kcp.eval.grade import RxClassGrader
from kcp.eval.tasks_tools import (
    RDFS_SUBCLASS_OF,
    multihop_question_fairness_errors,
    validate_multihop_witness,
    validate_task_suite,
)
from kcp.manifest import load_cartridge
from kcp.reasoner import named_class_hierarchy_path
from kcp.store import GRAPH_ABOX, KcpStore
from kcp.tools.reason import VALID_OPS

ROOT = Path(__file__).resolve().parents[1]
ACIDBASE = ROOT / "cartridges" / "chebi-acidbase"
CHEBI_MINI = ROOT / "cartridges" / "chebi-mini"
RXCLASS = ROOT / "cartridges" / "rxclass-core"
TASKS = ROOT / "evals" / "tasks"


def _load_suite(name: str) -> list[dict]:
    path = TASKS / name / "tasks.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _load_generator(fname: str):
    path = ROOT / "scripts" / fname
    spec = importlib.util.spec_from_file_location(fname[:-3], path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- acid-base suites (tiny cartridge, default tier) -----------------------


def test_acidbase_multihop_suites_validate() -> None:
    store = KcpStore.from_cartridge(load_cartridge(ACIDBASE))
    for depth in (2, 3):
        tasks = _load_suite(f"acidbase_multihop_{depth}")
        errors = validate_task_suite(tasks, store=store, fair_questions=True)
        assert errors == [], errors
        assert all(t["hop_count"] == depth for t in tasks)


def test_acidbase_suite_sizes_and_modalities() -> None:
    two = _load_suite("acidbase_multihop_2")
    three = _load_suite("acidbase_multihop_3")
    # 20 forced 2-hop and 6 forced 3-hop paths, four modalities minus the four
    # name-input variants dropped because the source name contains the answer.
    assert len(two) == 78
    assert len(three) == 22
    for tasks in (two, three):
        assert {t["modality"] for t in tasks} == {"ii", "is", "si", "ss"}
        for t in tasks:
            # gold form matches the declared modality's answer side
            if t["modality"] in {"ii", "si"}:
                assert "answer_contains" in t["expect"]
            else:
                assert "smiles_equals" in t["expect"]


def test_acidbase_generation_deterministic() -> None:
    gen = _load_generator("build_acidbase_multihop_tasks.py")
    first = gen.build(ACIDBASE / "ontology" / "abox.ttl")
    second = gen.build(ACIDBASE / "ontology" / "abox.ttl")
    assert first == second


def test_known_diphosphate_chain_is_exact_three_hop() -> None:
    """diphosphate -> ... -> trihydrogen diphosphate is a genuine 3-hop chain."""
    store = KcpStore.from_cartridge(load_cartridge(ACIDBASE))
    three = _load_suite("acidbase_multihop_3")
    row = next(t for t in three if t["source_iri"].endswith("CHEBI_18361"))
    assert row["hop_count"] == 3
    assert len(row["witness_iris"]) == 4
    assert validate_multihop_witness(row, store) == []


# --- witness logic on a synthetic store ------------------------------------


def _synthetic(edges: list[tuple[str, str]], labels: dict[str, str] | None = None) -> KcpStore:
    store = KcpStore()
    for s, o in edges:
        store.add_triple(s, RDFS_SUBCLASS_OF, o, GRAPH_ABOX)
    for iri, lab in (labels or {}).items():
        store.add_triple(
            iri, "http://www.w3.org/2000/01/rdf-schema#label", (lab, None, None),
            GRAPH_ABOX,
        )
    return store


A, B, C, D = (f"https://ex/{x}" for x in "ABCD")


def test_shortcut_is_rejected() -> None:
    # A reaches C in one hop AND via B; declaring a 2-hop witness must fail.
    store = _synthetic([(A, B), (B, C), (A, C)])
    task = {
        "id": "sc", "hop_count": 2, "witness_iris": [A, B, C],
        "witness_ops": ["subclass", "subclass"],
    }
    errors = validate_multihop_witness(task, store)
    assert any("exact-hop" in e for e in errors), errors


def test_ambiguous_branch_is_rejected() -> None:
    # A has two subClassOf successors, so a 2-hop endpoint is not unique.
    store = _synthetic([(A, B), (A, C), (B, D)])
    task = {
        "id": "amb", "hop_count": 2, "witness_iris": [A, B, D],
        "witness_ops": ["subclass", "subclass"],
    }
    errors = validate_multihop_witness(task, store)
    assert any("ambiguous" in e for e in errors), errors


def test_clean_forced_chain_passes() -> None:
    store = _synthetic([(A, B), (B, C)], labels={A: "a", B: "b", C: "c"})
    task = {
        "id": "ok", "hop_count": 2, "witness_iris": [A, B, C],
        "witness_ops": ["subclass", "subclass"],
    }
    assert validate_multihop_witness(task, store) == []


def test_intermediate_exposure_rejected() -> None:
    store = _synthetic([(A, B), (B, C)], labels={B: "aminobenzene"})
    task = {
        "id": "leak", "witness_iris": [A, B, C],
        "question": "Is A eventually aminobenzene's parent?",
    }
    errors = multihop_question_fairness_errors(task, store)
    assert any("intermediate" in e for e in errors), errors


def test_endpoint_leak_gated_by_flag() -> None:
    store = _synthetic([(A, B), (B, C)], labels={C: "carboxylate"})
    q = "What sits two steps above A: is it carboxylate?"
    leaky = {"id": "e1", "witness_iris": [A, B, C], "question": q}
    assert any("gold answer" in e for e in multihop_question_fairness_errors(leaky, store))
    shown = {**leaky, "id": "e2", "endpoint_in_prompt": True}
    assert not any("gold answer" in e for e in multihop_question_fairness_errors(shown, store))


# --- reasoner fast hierarchy path ------------------------------------------


def test_hierarchy_path_op_is_wired() -> None:
    assert "hierarchy_path" in VALID_OPS


def test_named_class_hierarchy_path_finds_and_rejects() -> None:
    cart = load_cartridge(CHEBI_MINI)
    store = KcpStore.from_cartridge(cart)
    pairs = [
        (str(r["s"]["value"]), str(r["o"]["value"]))
        for r in store.query(
            "SELECT ?s ?o WHERE { ?s <%s> ?o . ?o <%s> ?g . FILTER(isIRI(?g)) } LIMIT 1"
            % (RDFS_SUBCLASS_OF, RDFS_SUBCLASS_OF)
        ).bindings
    ]
    child, mid = pairs[0]
    grand = str(
        store.query(
            "SELECT ?g WHERE { <%s> <%s> ?g } LIMIT 1" % (mid, RDFS_SUBCLASS_OF)
        ).bindings[0]["g"]["value"]
    )
    hit = named_class_hierarchy_path(cart, child, grand)
    assert hit["entailed"] and hit["hop_count"] == 2
    assert hit["path"] == [child, mid, grand]
    miss = named_class_hierarchy_path(cart, grand, child)
    assert miss["entailed"] is False and miss["path"] == []


# --- rxclass multi-hop graders ---------------------------------------------


def test_rxclass_multihop_grader_dispatch() -> None:
    grader = RxClassGrader(groups=[], mechanisms=[])
    pos = {"family": "mh-rx-bool-pos", "expect": {"answer_contains": ["yes"]},
           "question": "Is X a kind of Y?"}
    neg = {"family": "mh-rx-bool-neg", "expect": {"answer_contains": ["no"]},
           "question": "Is X a kind of Z?"}
    choice = {"family": "mh-rx-choice",
              "expect": {"answer_contains": ["Suzuki-Miyaura Coupling"]},
              "question": "For X, is the typical classification Suzuki-Miyaura "
                          "Coupling or Amide Coupling?"}
    assert grader.grade("Yes.", pos).lenient
    assert not grader.grade("No.", pos).lenient
    assert grader.grade("No, it is not.", neg).lenient
    assert grader.grade("Suzuki-Miyaura Coupling.", choice).lenient
    assert not grader.grade("Amide Coupling.", choice).lenient


# --- rxclass suite (large graph, slow tier) --------------------------------


@pytest.mark.slow
def test_rxclass_multihop_suite_valid_and_balanced() -> None:
    store = KcpStore.from_cartridge(load_cartridge(RXCLASS))
    tasks = _load_suite("rxclass_multihop")
    assert validate_task_suite(tasks, store=store, fair_questions=True) == []
    two = [t for t in tasks if t["hop_count"] == 2]
    three = [t for t in tasks if t["hop_count"] == 3]
    assert len(two) == 80 and len(three) == 80
    for group in (two, three):
        fams = {}
        for t in group:
            fams[t["family"]] = fams.get(t["family"], 0) + 1
        # balanced rotation across the three forms
        assert min(fams.values()) >= 25
        assert set(fams) == {"mh-rx-bool-pos", "mh-rx-bool-neg", "mh-rx-choice"}
