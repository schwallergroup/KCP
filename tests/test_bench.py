"""The paper pipeline: task loading, RAG retrieval, grading of shipped results, figures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from rdflib import Graph, URIRef

from kcp.bench import rag
from kcp.bench.config import BENCHMARKS, MODELS, RAW_ROOT, cartridge_for
from kcp.bench.grade import grade, summarize
from kcp.bench.run import Unit, build_messages, build_queue
from kcp.bench.tasks import load_all_tasks, tasks_for_benchmark

TASK_COUNTS = {"acidbase": 200, "rxclass": 80, "rxclass_2hop": 80, "rxclass_3hop": 80}


@pytest.fixture(scope="module")
def tasks():
    return load_all_tasks()


def test_task_counts(tasks) -> None:
    assert {b: len(tasks_for_benchmark(tasks, b)) for b in BENCHMARKS} == TASK_COUNTS


def test_queue_skips_completed_items(tasks, tmp_path: Path) -> None:
    kwargs = {"benchmarks": ["rxclass"], "arms": ["one_shot"], "models": ["glm"], "runs": [0], "limit": 3}
    queue = build_queue(tasks, tmp_path, **kwargs)
    assert len(queue) == 3
    done = queue[0]
    path = done.out_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(f'{{"item_id": "{done.task["_item_id"]}", "error": null}}\n', encoding="utf-8")
    assert len(build_queue(tasks, tmp_path, **kwargs)) == 2


def test_resume_over_shipped_results_only_retries_errors(tasks) -> None:
    """The shipped matrix is complete; the only pending units are Apertus cartridge
    episodes that ended in an API error (invalid native tool calls)."""
    queue = build_queue(
        tasks,
        RAW_ROOT,
        benchmarks=BENCHMARKS,
        arms=["one_shot", "rag", "cartridge"],
        models=list(MODELS),
        runs=[0, 1, 2],
    )
    assert len(queue) == 160
    assert {(u.arm, u.model) for u in queue} == {("cartridge", "apertus")}


def test_rag_prompt_retrieves_the_asked_entity(tasks) -> None:
    task = next(t for t in tasks_for_benchmark(tasks, "acidbase") if t["_suite"] == "acidbase_ii")
    messages, retrieved = build_messages(Unit("acidbase", "rag", "glm", 0, task))
    assert len(retrieved) == 5
    assert task["input_iri"] in retrieved
    assert task["question"] in messages[-1]["content"]


def test_rag_documents_are_deterministic() -> None:
    abox = cartridge_for("acidbase") / "ontology" / "abox.ttl"
    assert [d.iri for d in rag.flatten_abox(abox)] == [d.iri for d in rag.flatten_abox(abox)]


@pytest.mark.slow
def test_regrade_shipped_results_slice(tmp_path: Path) -> None:
    """Regrading the shipped raw records reproduces the published glm/cartridge numbers."""
    raw = tmp_path / "raw"
    for bench in BENCHMARKS:
        shutil.copytree(RAW_ROOT / bench / "cartridge" / "glm", raw / bench / "cartridge" / "glm")
    rows, accuracy = grade(tmp_path, raw)
    assert len(rows) == 3 * sum(TASK_COUNTS.values())
    cells = {a["benchmark"]: a for a in accuracy if a["scope"] == "full" and a["group"] == "all"}
    assert {b: (c["strict_mean"], c["strict_sd"]) for b, c in cells.items()} == {
        "acidbase": (0.9783, 0.0076),
        "rxclass": (0.9875, 0.0),
        "rxclass_2hop": (0.9458, 0.026),
        "rxclass_3hop": (1.0, 0.0),
    }
    assert summarize(rows) == accuracy


def test_figures_render_from_a_small_slice(tmp_path: Path) -> None:
    from kcp.bench.figures import open_weight

    rows = [
        {"benchmark": "rxclass", "arm": arm, "model": model, "run_index": run, "group": "f1", "strict": ok}
        for arm in ("one_shot", "rag", "cartridge")
        for model in ("glm", "oss")
        for run in ("0", "1")
        for ok in ("True", "False")
    ]
    open_weight.render(rows, tmp_path)
    assert {p.name for p in tmp_path.glob("*.png")} == {
        "fig_arm_comparison_rxclass.png",
        "fig_rxclass_by_family.png",
    }


@pytest.mark.slow
def test_namerxn_figure_facts_match_cartridge() -> None:
    from kcp.bench.figures.namerxn import CLASSES

    ns = "https://kcp.dev/rxclass#"
    g = Graph()
    for name in ("abox.ttl", "tbox.owl"):
        g.parse(cartridge_for("rxclass") / "ontology" / name, format="turtle")
    for cls in CLASSES:
        node = URIRef(ns + "C_" + cls["code"].replace(".", "_"))
        for prop, values in (
            ("code", [cls["code"]]),
            ("hasFunctionalGroup", cls["functional_groups"]),
            ("hasMechanism", cls["mechanisms"]),
            ("smirks", cls["smirks"]),
        ):
            assert sorted(str(o) for o in g.objects(node, URIRef(ns + prop))) == sorted(values)


def test_model_table_is_consistent() -> None:
    assert all(m.short == k for k, m in MODELS.items())
    assert {m.short for m in MODELS.values() if m.reasoning} == {"deepseek", "oss", "qwen", "glm"}
